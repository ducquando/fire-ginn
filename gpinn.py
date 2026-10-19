import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ============================================================
# CONFIG
# ============================================================

SAVE_ROOT = "milestone9.1"
CANVAS_SIZE, NEIGHBOR_OFFSET = 1, 0.05
X_MIN, X_MAX, Y_MIN, Y_MAX = -CANVAS_SIZE, CANVAS_SIZE, -CANVAS_SIZE, CANVAS_SIZE
INPUT_DIM, LATENT_DIM = 2, 2

N_DATA, N_BOUNDARY, N_PHYSICS, N_DIVERSITY, N_LATENT = 4, 500, 5000, 1500, 8
LAMBDA_DATA, LAMBDA_BOUNDARY, LAMBDA_PHYSICS, LAMBDA_DIVERSITY = 16.0, 100.0, 1.0, 0.1

OCCUPANCY_TEMPERATURE, DIVERSITY_SCALE, EPS = 0.10, 0.05, 1e-4
EPOCHS, LR = 10000, 1e-3
GRID_SIZE = 300
SEED = 42

# ============================================================
# GENERATIVE PINN FOR CONTINUOUS SHAPE RECONSTRUCTION
# ============================================================

class GenPINN(nn.Module):
    """
    Generative neural network representing a signed level-set function.
    Input: [x, y, z] where z is latent variable
    Output: u(x, y)
        - u = 0       -> fire front
        - u < 0       -> inside the fire front
        - u > 0       -> outside the fire front
    """
    def __init__(self, x_min=X_MIN, x_max=X_MAX, y_min=Y_MIN, y_max=Y_MAX):
        super().__init__()
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max

        # Build spatial layers
        layers = [64, 128, 64]
        self.spatials = nn.ModuleList()
        curr_dim = INPUT_DIM
        for dim in layers:
            layer = nn.Linear(curr_dim, dim)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.spatials.append(layer)
            curr_dim = dim

        # Build latent layers
        self.latents = nn.ModuleList()
        for dim in layers:
            layer = nn.Linear(LATENT_DIM, dim * 2)
            nn.init.xavier_normal_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)
            self.latents.append(layer)

        # Build output layers
        self.output_layer = nn.Linear(layers[-1], 1)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)


    def forward(self, xy, z):
        B, N = z.shape[0], xy.shape[0]
        h = xy.unsqueeze(0).expand(B, N, 2)

        # Fuze spatial and latent vectors together
        for spatial_layer, latent_layer in zip(self.spatials, self.latents):
            spatial, latent = spatial_layer(h), latent_layer(z)
            gamma, beta = torch.chunk(latent, 2, dim=-1)
            gamma = gamma.unsqueeze(1)
            beta =  beta.unsqueeze(1)
            h = torch.tanh(gamma * spatial + beta)
        return self.output_layer(h)


# ============================================================
# GENERATE DATA
# ============================================================

def generate_circle(n_points=1000):
    """
    Generate the ground-truth circle.
    """
    rng = np.random.default_rng(SEED)
    center = (rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25))
    radius = rng.uniform(0.4, 0.7)
    
    cx, cy = center
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)
    circle_xy = np.column_stack([x, y])
    return torch.tensor(circle_xy, dtype=torch.float32)


def generate_rectangle(n_points=1000):
    """
    Generate the ground-truth rectangle.
    """
    rng = np.random.default_rng(SEED)
    center = (rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25))
    length = rng.uniform(0.4, 0.7)
    
    cx, cy = center
    w2, h2 = length / 2, length / 2
    n, rem = n_points // 4, n_points % 4    # Number of points per edge

    counts = [n, n, n, n]
    for i in range(rem):
        counts[i] += 1

    # Bottom edge
    x1 = np.linspace(cx - w2, cx + w2, counts[0], endpoint=False)
    y1 = np.full_like(x1, cy - h2)

    # Right edge
    y2 = np.linspace(cy - h2, cy + h2, counts[1], endpoint=False)
    x2 = np.full_like(y2, cx + w2)

    # Top edge
    x3 = np.linspace(cx + w2, cx - w2, counts[2], endpoint=False)
    y3 = np.full_like(x3, cy + h2)

    # Left edge
    y4 = np.linspace(cy + h2, cy - h2, counts[3], endpoint=False)
    x4 = np.full_like(y4, cx - w2)

    rectangle_xy = np.column_stack([np.concatenate([x1, x2, x3, x4]), np.concatenate([y1, y2, y3, y4])])
    return torch.tensor(rectangle_xy, dtype=torch.float32)


def generate_curve(n_points=1000):
    rng = np.random.default_rng(SEED)
    theta = np.sort(rng.uniform(0, 2 * np.pi, n_points))
    radius = 0.55 * (
        1.0
        + 0.20 * np.sin(3 * theta + 0.5)
        + 0.12 * np.cos(5 * theta - 0.4)
        + 0.07 * np.sin(7 * theta)
    )
    x = 1.08 * radius * np.cos(theta)
    y = 0.90 * radius * np.sin(theta)

    curve_xy =  np.column_stack([x, y])
    return torch.tensor(curve_xy, dtype=torch.float32)


def create_observation_vector(xy):
    """
    Create observation vector with directions pointing outside the observed shape.
    """
    center = xy.mean(dim=0, keepdim=True)
    direction = xy - center
    direction = direction / torch.linalg.vector_norm(direction, dim=1, keepdim=True)
    return torch.cat([xy, direction], dim=1)


def generate_data_vector(xy):
    """
    Generate specific points from observational data for data loss.
    """
    return create_observation_vector(xy)


def generate_physics_vector(n_points=N_PHYSICS):
    """
    Generate random points for physics loss.
    """
    xy = torch.rand(n_points, 2) * (2 * CANVAS_SIZE) - CANVAS_SIZE
    return xy


def generate_boundary_vector(n_points=N_BOUNDARY):
    """
    Generate points along the four edges with outward-pointing direction for boundary loss.
    """
    n = n_points // 4
    values = torch.linspace(-1, 1, n)

    bottom = torch.stack([values, torch.full_like(values, Y_MIN)], dim=1)
    top = torch.stack([values, torch.full_like(values, Y_MAX)], dim=1)
    left = torch.stack([torch.full_like(values, X_MIN), values], dim=1)
    right = torch.stack([torch.full_like(values, X_MAX), values], dim=1)
    xy = torch.cat([bottom, top, left, right], dim=0)

    # Outward directions
    bottom_dir = torch.tensor([0.0, -1.0]).expand(n, 2)
    top_dir = torch.tensor([0.0, 1.0]).expand(n, 2)
    left_dir = torch.tensor([-1.0, 0.0]).expand(n, 2)
    right_dir = torch.tensor([1.0, 0.0]).expand(n, 2)
    direction = torch.cat([bottom_dir, top_dir, left_dir, right_dir], dim=0)
    return torch.cat([xy, direction], dim=1)


def generate_diversity_vector(n_points=N_DIVERSITY):
    """
    Random x and y coordinations for diversity loss.
    """
    xy = torch.rand(n_points, 2)
    xy = (xy * 2.0 - 1.0)
    return create_observation_vector(xy)


def generate_data_points(shape, n_points=N_DATA):
    """
    Random x and y coordinations for data loss.
    """
    # Referenced shape
    if shape == "rect":
        reference_xy = generate_rectangle()
    elif shape == "circle":
        reference_xy = generate_circle()
    elif shape == "curve":
        reference_xy = generate_curve()
    else:
        raise TypeError("Shape name is not supported. It must be rect, circle, or curve.")
    
    # Random coordination
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(reference_xy), size=n_points, replace=False)
    xy = reference_xy[indices].clone()
    return xy


# ============================================================
# LOSS FUNCTIONS
# ============================================================

def physics_loss(model, physics_vector, z_batch):
    """
    Physics condition based on Eikonal equation: ||grad(u(x, y))|| = 1.
    """
    xy = physics_vector[:, :2].detach().clone().requires_grad_(True)
    u = model(xy, z_batch)

    total_loss = 0.0
    for i in range(len(z_batch)):
        u_i = u[i]
        grad_u = torch.autograd.grad(u_i, xy, grad_outputs=torch.ones_like(u_i), create_graph=True, retain_graph=True)[0]
        gradient_norm = torch.linalg.vector_norm(grad_u, dim=1, keepdim=True)
        total_loss += torch.mean((gradient_norm - 1.0) ** 2)
    return total_loss / len(z_batch)


def boundary_loss(model, boundary_vector, z_batch, eps=EPS):
    """
    Boundary (bottom, top, left, right) condition: u(x, y) > 0
    """
    xy = boundary_vector[:, :2]
    u = model(xy, z_batch)
    return torch.mean(torch.relu(eps - u) ** 2)


def data_loss(model, data_vector, z_batch, offset=NEIGHBOR_OFFSET, eps=EPS):
    """
    Fire-front, left, right conditions: u(x, y) = 0
    Outside (ahead) condition: u(x, y) > 0
    Inside (back) condition: u(x, y) < 0
    """
    xy, direction = data_vector[:, :2], data_vector[:, 2:]
    orthogonal = torch.stack([-direction[:, 1], direction[:, 0]], dim=1)

    xy_ahead = xy + offset * direction
    xy_back = xy - offset * direction
    xy_left = xy + offset * orthogonal
    xy_right = xy - offset * orthogonal

    u_front = model(xy, z_batch)
    u_left = model(xy_left, z_batch)
    u_right = model(xy_right, z_batch)
    u_ahead = model(xy_ahead, z_batch)
    u_back = model(xy_back, z_batch)

    loss_front = torch.mean(u_front ** 2)
    loss_left = torch.mean(u_left ** 2)
    loss_right = torch.mean(u_right ** 2)
    loss_ahead = torch.mean(torch.relu(eps - u_ahead) ** 2)
    loss_back = torch.mean(torch.relu(eps + u_back) ** 2)
    return loss_front + loss_left + loss_right + loss_ahead + loss_back


def diversity_loss(model, diversity_vector, z_batch):
    """
    Diversity condition: exp(-d(u_i(x, y), u_j(x, y)) / scale)
        where d(,) is the distance is the difference between two fires' occupancy
    """
    xy = diversity_vector[:, :2]
    u = model(xy, z_batch).squeeze(-1)

    # Approximate occupancy of the fire region
    occupancy = torch.sigmoid(-u / OCCUPANCY_TEMPERATURE)
    pairwise_losses = []
    B = occupancy.shape[0]
    for i in range(B):
        for j in range(i+1, B):
            distance = torch.mean(torch.abs(occupancy[i] - occupancy[j]))
            loss = torch.exp(-distance / DIVERSITY_SCALE)
            pairwise_losses.append(loss)
    if not pairwise_losses:
        return occupancy.new_zeros(())
    return torch.stack(pairwise_losses).mean()


# ============================================================
# TRAINING
# ============================================================

def train_model(model, device, physics_vector, boundary_vector, data_vector, diversity_vector, z):
    """
    Train PINN
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=500, factor=0.5, min_lr=1e-6)

    physics_vector = physics_vector.to(device)
    boundary_vector = boundary_vector.to(device)
    data_vector = data_vector.to(device)
    diversity_vector = diversity_vector.to(device)
    z = z.to(device)

    print("Starting training...")
    start_time = time.time()
    losses, physics_losses, boundary_losses, data_losses, diversity_losses = [], [], [], [], []

    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()

        loss_physics = physics_loss(model, physics_vector, z)
        loss_boundary = boundary_loss(model, boundary_vector, z)
        loss_data = data_loss(model, data_vector, z)
        loss_diversity = diversity_loss(model, diversity_vector, z)
        total_loss = LAMBDA_DATA * loss_data + LAMBDA_BOUNDARY * loss_boundary + LAMBDA_PHYSICS * loss_physics + LAMBDA_DIVERSITY * loss_diversity

        # Backpropagation
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step(total_loss.detach())

        # Store losses
        losses.append(total_loss.item())
        physics_losses.append(loss_physics.item())
        boundary_losses.append(loss_boundary.item())
        data_losses.append(loss_data.item())
        diversity_losses.append(loss_diversity.item())

        # Progress
        if (epoch == 1 or epoch % 500 == 0):
            print(
                f"Epoch {epoch:5d}: "
                f"Total = {total_loss.item():.6f}, "
                f"Physics = {loss_physics.item():.6f}, ",
                f"Boundary = {loss_boundary.item():.6f}, ",
                f"Data = {loss_data.item():.6f}, ",
                f"Diversity = {loss_diversity.item():.6f}",
            )

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")

    return {
        "total": losses,
        "physics": physics_losses,
        "boundary": boundary_losses,
        "data": data_losses,
        "diversity": diversity_losses,
    }


# ============================================================
# VALIDATION
# ============================================================

def evaluate_model(model, device, z, grid_size=GRID_SIZE):
    """
    Evaluate one generated fire front
    """
    x = np.linspace(X_MIN, X_MAX, grid_size)
    y = np.linspace(Y_MIN, Y_MAX, grid_size)
    X, Y = np.meshgrid(x, y)
    xy = np.column_stack([X.ravel(), Y.ravel()])
    xy_tensor = torch.tensor(xy, dtype=torch.float32, device=device)
    if z.dim() == 1:
        z = z.unsqueeze(0)
    z = z.to(device)

    model.eval()
    with torch.no_grad():
        prediction = model(xy_tensor, z).cpu().numpy()
    U = prediction.reshape(grid_size, grid_size)

    return X, Y, U


def plot_result(model, device, z, data_vector, grid_size=GRID_SIZE, thresholds=[0], suffix=""):
    """
    Visualize a generated fire front
    """
    X, Y, U = evaluate_model(model, device, z, grid_size)
    data_vector = data_vector.cpu().numpy()
    xy, direction = data_vector[:, :2], data_vector[:, 2:]

    _, ax = plt.subplots(figsize=(9, 9))

    # Prediction
    contour = ax.contourf(X, Y, U, levels=50, alpha=0.6, cmap="RdYlGn")
    plt.colorbar(contour, ax=ax, label="Signed level-set value")
    ax.contour(X, Y, U, levels=thresholds, linewidths=2.5, colors=["red"], zorder=2)

    # Observations
    ax.scatter(xy[:,0], xy[:,1], color="black", s=45, zorder=1, label="Observations")
    ax.quiver(xy[:,0], xy[:,1], direction[:,0], direction[:,1], color="black", width=0.003, zorder=1, scale=1/NEIGHBOR_OFFSET, scale_units="x")

    ax.set_title("Generative PINN Fire-Front Reconstruction")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{SAVE_ROOT}/{suffix}.png", dpi=200)
    plt.show()


def plot_loss(losses):
    """
    Visualize all training losses
    """
    plt.figure(figsize=(10, 6))

    plt.plot(losses["total"], label="Total")
    plt.plot(losses["physics"], label="Physics")
    plt.plot(losses["boundary"], label="Boundary")
    plt.plot(losses["data"], label="Data")
    plt.plot(losses["diversity"], label="Diversity")

    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("Generative PINN Training Loss")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    
    # Check for GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    VERSION = "1"
    SHAPE = "curve"      # either "rect", "circle", "curve"

    # Setup rand seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Generate inputs
    data_points = generate_data_points(SHAPE)
    data_vector = generate_data_vector(data_points)
    physics_vector = generate_physics_vector()
    boundary_vector = generate_boundary_vector()
    diversity_vector = generate_diversity_vector()
    z_vector = torch.randn(N_LATENT, LATENT_DIM)
    
    # Train model
    model = GenPINN().to(device)
    losses = train_model(model, device, physics_vector, boundary_vector, data_vector, diversity_vector, z_vector)
    torch.save(model.state_dict(), f"{SAVE_ROOT}/{SHAPE}_{N_DATA}_{VERSION}.pt")
    # checkpoint = torch.load(f"{SAVE_ROOT}/{SHAPE}_{N_DATA}_{VERSION}.pt", weights_only=True)
    # model.load_state_dict(checkpoint)

    # Visualize results
    plot_loss(losses)
    for i in range(5):
        z_test = torch.randn(1, LATENT_DIM)
        plot_result(model, device, z_test, data_vector, suffix=f"{SHAPE}_{N_DATA}_{VERSION}_{i}")


if __name__ == "__main__":
    main()
