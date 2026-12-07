import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ============================================================
# CONFIG
# ============================================================

SAVE_ROOT = "."
CANVAS_SIZE = 1
X_MIN, X_MAX, Y_MIN, Y_MAX = -CANVAS_SIZE, CANVAS_SIZE, -CANVAS_SIZE, CANVAS_SIZE
INPUT_DIM, LATENT_DIM = 2, 2

N_DATA, N_EXTERIOR, N_PHYSICS, N_LATENT = 4, 400, 1000, 8
LAMBDA_DATA, LAMBDA_ANCHOR, LAMBDA_PHYSICS, LAMBDA_DIVERSITY = 1.0, 1.0, 1.0, 0.1

DIV_EPS = 1e-8
ANCHOR_MARGIN = 0.2
N_BOUNDARY_CANDIDATES, MIN_BOUNDARY_POINTS = 192, 16
NEWTON_STEPS, NEWTON_MAX_STEP, BOUNDARY_TOL = 4, 0.15, 0.02
REPULSION_STEPS, REPULSION_K,REPULSION_STRENGTH, REPULSION_MAX_MOVE = 6, 8, 0.5, 0.03
REPROJECTION_STEPS = 4

EPOCHS, DIV_WARMUP_EPOCHS, LR = 3000, 500, 1e-3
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

        # Build hidden layers
        layers = [256, 256, 256]
        self.layers = nn.ModuleList()
        curr_dim = INPUT_DIM + LATENT_DIM
        for dim in layers:
            self.layers.append(nn.Linear(curr_dim, dim))
            curr_dim = dim

        # Build output layer
        self.output_layer = nn.Linear(curr_dim, 1)


    def forward(self, xy, z):
        B, N = z.shape[0], xy.shape[0]
        xy_batch = xy.unsqueeze(0).expand(B, N, INPUT_DIM)
        z_batch = z.unsqueeze(1).expand(B, N, LATENT_DIM)

        # Concatenate spatial and latent vectors together
        h = torch.cat([xy_batch, z_batch], dim=-1)
        return self.forward_field(h).reshape(B, N, 1)


    def forward_field(self, h):
        h = h.reshape(-1, INPUT_DIM + LATENT_DIM)
        for layer in self.layers:
            h = torch.tanh(layer(h))
        return self.output_layer(h)


# ============================================================
# GENERATE DATA
# ============================================================

def generate_curve(n_points=N_DATA):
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


def generate_anchor_vectors(xy, n_points=N_EXTERIOR):
    """
    Generate an inside anchor at the observed centroid and outside anchors along the four edges.
    """
    inside = xy.mean(dim=0, keepdim=True)

    n = n_points // 4
    x = torch.linspace(X_MIN, X_MAX, n, device=xy.device)
    y = torch.linspace(Y_MIN, Y_MAX, n, device=xy.device)

    top = torch.stack([x, torch.full_like(x, Y_MAX)], dim=1)
    bottom = torch.stack([x, torch.full_like(x, Y_MIN)], dim=1)
    left = torch.stack([torch.full_like(y, X_MIN), y], dim=1)
    right = torch.stack([torch.full_like(y, X_MAX), y], dim=1)
    outside = torch.cat([top, bottom, left, right], dim=0)
    return inside, outside


def generate_physics_vector(n_points=N_PHYSICS, device=None):
    """
    Generate random points for physics loss.
    """
    xy = torch.rand(n_points, 2, device=device) * (2 * CANVAS_SIZE) - CANVAS_SIZE
    return xy


# ============================================================
# LOSS FUNCTIONS
# ============================================================

def physics_loss(model, physics_vector, z_batch):
    """
    Physics condition based on Eikonal equation: ||grad(u(x, y))|| = 1.
    """
    B, N = z_batch.shape[0], physics_vector.shape[0]
    xy = physics_vector.unsqueeze(0).expand(B, N, INPUT_DIM).clone().detach().requires_grad_(True)
    z = z_batch.unsqueeze(1).expand(B, N, LATENT_DIM)

    # Each latent shape has its own spatial coordinates for differentiation
    h = torch.cat([xy, z], dim=-1)
    u = model.forward_field(h)

    grad_u = torch.autograd.grad(u, xy, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    gradient_norm = torch.linalg.vector_norm(grad_u, dim=-1)
    return torch.mean((gradient_norm - 1.0) ** 2)


def anchor_loss(model, inside_vector, outside_vector, z_batch, margin=ANCHOR_MARGIN):
    """
    Inside condition: u(x, y) <= -margin
    Outside condition: u(x, y) >= margin
    """
    u_inside = model(inside_vector, z_batch)
    u_outside = model(outside_vector, z_batch)

    loss_inside = torch.mean(torch.relu(u_inside + margin) ** 2)
    loss_outside = torch.mean(torch.relu(margin - u_outside) ** 2)
    return loss_inside + loss_outside


def data_loss(model, data_vector, z_batch):
    """
    Fire-front condition: u(x, y) = 0
    """
    u = model(data_vector, z_batch)
    return torch.mean(u ** 2)


def project_to_boundary(model, xy, z, n_steps=NEWTON_STEPS):
    """
    Project points toward the zero-level set using bounded Newton steps.
    """
    xy = xy.detach().clone()
    for _ in range(n_steps):
        with torch.enable_grad():
            xy = xy.detach().requires_grad_(True)
            u = model(xy, z.unsqueeze(0)).reshape(-1)
            grad_u = torch.autograd.grad(u.sum(), xy, create_graph=False)[0]

        gradient_norm_sq = grad_u.square().sum(dim=1, keepdim=True).clamp_min(DIV_EPS)
        step = u.detach().unsqueeze(1) * grad_u.detach() / gradient_norm_sq

        # Avoid excessively large updates
        step_norm = step.norm(dim=1, keepdim=True)
        step = step * (NEWTON_MAX_STEP / step_norm.clamp_min(NEWTON_MAX_STEP))
        xy = (xy.detach() - step).clamp(-CANVAS_SIZE, CANVAS_SIZE)
    return xy.detach()


def sample_boundary_points(model, z):
    """
    Generate detached points approximately lying on the fire front: u(x, y) = 0.
    """
    theta = 2 * torch.pi * torch.rand(N_BOUNDARY_CANDIDATES, device=z.device)
    radius = 0.25 + 0.65 * torch.rand(N_BOUNDARY_CANDIDATES, device=z.device)
    xy = torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=1)
    xy = project_to_boundary(model, xy, z)

    # Keep only points sufficiently close to the fire front
    with torch.no_grad():
        residual = model(xy, z.unsqueeze(0)).reshape(-1).abs()
    return xy[residual < BOUNDARY_TOL].detach()


def repel_boundary_points(model, boundary, z):
    """
    Spread boundary points along their local tangent and reproject them onto the fire front.
    """
    xy = boundary.detach().clone()
    if len(xy) < 3:
        return xy

    for _ in range(REPULSION_STEPS):
        # Find nearby boundary points and calculate repulsive movement
        with torch.no_grad():
            k = min(REPULSION_K, len(xy) - 1)
            distances = torch.cdist(xy, xy)
            distances.fill_diagonal_(float("inf"))
            knn_dist, knn_idx = distances.topk(k, dim=1, largest=False)

            differences = xy.unsqueeze(1) - xy[knn_idx]
            sigma = knn_dist[:, :1].median().clamp_min(1e-5)
            weights = torch.exp(-knn_dist.square() / (2 * sigma.square()))
            movement = (weights.unsqueeze(-1) * differences).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(DIV_EPS)

        # Calculate surface normals
        with torch.enable_grad():
            xy_grad = xy.detach().requires_grad_(True)
            u = model(xy_grad, z.unsqueeze(0)).reshape(-1)
            grad_u = torch.autograd.grad(u.sum(), xy_grad, create_graph=False)[0]
        normals = nn.functional.normalize(grad_u.detach(), dim=1, eps=DIV_EPS)

        # Remove the normal component and limit tangential movement
        movement = movement - (movement * normals).sum(dim=1, keepdim=True) * normals
        movement = REPULSION_STRENGTH * movement
        move_norm = movement.norm(dim=1, keepdim=True)
        movement = movement * (REPULSION_MAX_MOVE / move_norm.clamp_min(REPULSION_MAX_MOVE))
        xy = (xy + movement).clamp(-CANVAS_SIZE, CANVAS_SIZE).detach()

        # Reproject points to the fire front
        xy = project_to_boundary(model, xy, z, n_steps=REPROJECTION_STEPS)

    with torch.no_grad():
        residual = model(xy, z.unsqueeze(0)).reshape(-1).abs()
    return xy[residual < BOUNDARY_TOL].detach()


def boundary_arc_weights(boundary):
    """
    Approximate arc-length weights for a single closed contour ordered around its centroid.
    """
    center = boundary.mean(dim=0)
    angles = torch.atan2(boundary[:, 1] - center[1], boundary[:, 0] - center[0])
    order = torch.argsort(angles)
    xy = boundary[order]

    # Each point represents half of each adjacent segment
    d_prev = torch.linalg.vector_norm(xy - torch.roll(xy, 1, dims=0), dim=1)
    d_next = torch.linalg.vector_norm(torch.roll(xy, -1, dims=0) - xy, dim=1)
    weights = 0.5 * (d_prev + d_next)
    return order, weights


def diversity_loss(model, z_batch):
    """
    Diversity condition: exp(-delta)
        where delta is the normalized GINN nearest-neighbor diversity of generated fire fronts.
    """
    B = len(z_batch)
    if B < 2:
        return z_batch.new_zeros(())

    # Find detached boundary points for each latent shape
    boundaries = []
    for i in range(B):
        boundary = sample_boundary_points(model, z_batch[i])
        if len(boundary) < MIN_BOUNDARY_POINTS:
            return z_batch.new_zeros(())
        boundary = repel_boundary_points(model, boundary, z_batch[i])
        if len(boundary) < MIN_BOUNDARY_POINTS:
            return z_batch.new_zeros(())
        boundaries.append(boundary)

    # Approximate cross-boundary integrals using arc-length weights
    directed_rows = []
    for boundary in boundaries:
        order, weights = boundary_arc_weights(boundary)
        u = model(boundary[order], z_batch).reshape(B, -1)
        integral = (u.square() * weights.unsqueeze(0)).sum(dim=1)
        directed_rows.append(integral)
    directed = torch.stack(directed_rows, dim=0)

    # Calculate symmetric geometric distances and exclude self-distances
    distances = torch.sqrt(directed + directed.T + DIV_EPS)
    mask = torch.eye(B, device=distances.device, dtype=torch.bool)
    distances = distances.masked_fill(mask, float("inf"))

    # Aggregate nearest-neighbor distances and normalize by batch size
    nearest = distances.min(dim=1).values
    delta = torch.sqrt(nearest + DIV_EPS).sum().square() / (B ** 2)
    return torch.exp(-delta)


# ============================================================
# TRAINING
# ============================================================

def train_model(model, device, data_vector, inside_vector, outside_vector):
    """
    Train PINN
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    data_vector = data_vector.to(device)
    inside_vector = inside_vector.to(device)
    outside_vector = outside_vector.to(device)

    model.train()
    print("Starting training...")
    start_time = time.time()
    losses, physics_losses, anchor_losses, data_losses, diversity_losses = [], [], [], [], []

    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()

        # Resample latent and physics vectors at every epoch
        z = torch.randn(N_LATENT, LATENT_DIM, device=device)
        physics_vector = generate_physics_vector(device=device)

        loss_physics = physics_loss(model, physics_vector, z)
        loss_anchor = anchor_loss(model, inside_vector, outside_vector, z)
        loss_data = data_loss(model, data_vector, z)

        # Enable diversity after warm-up
        if epoch > DIV_WARMUP_EPOCHS:
            loss_diversity = diversity_loss(model, z)
        else:
            loss_diversity = z.new_zeros(())
        total_loss = LAMBDA_DATA * loss_data + LAMBDA_ANCHOR * loss_anchor + LAMBDA_PHYSICS * loss_physics + LAMBDA_DIVERSITY * loss_diversity

        # Backpropagation
        total_loss.backward()
        optimizer.step()

        # Store losses
        losses.append(total_loss.item())
        physics_losses.append(loss_physics.item())
        anchor_losses.append(loss_anchor.item())
        data_losses.append(loss_data.item())
        diversity_losses.append(loss_diversity.item())

        # Progress
        if (epoch == 1 or epoch % 500 == 0):
            print(
                f"Epoch {epoch:5d}: "
                f"Total = {total_loss.item():.6f}, "
                f"Physics = {loss_physics.item():.6f}, "
                f"Anchor = {loss_anchor.item():.6f}, "
                f"Data = {loss_data.item():.6f}, "
                f"Diversity = {loss_diversity.item():.6f}",
            )

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")

    return {
        "total": losses,
        "physics": physics_losses,
        "anchor": anchor_losses,
        "data": data_losses,
        "diversity": diversity_losses,
    }


# ============================================================
# VALIDATION
# ============================================================

def evaluate_model(model, device, z, grid_size=GRID_SIZE, chunk_size=10000):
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
        predictions = []
        for chunk in xy_tensor.split(chunk_size):
            predictions.append(model(chunk, z).cpu())
        prediction = torch.cat(predictions, dim=1).numpy()
    U = prediction.reshape(grid_size, grid_size)

    return X, Y, U


def plot_result(model, device, z, data_vector, grid_size=GRID_SIZE, thresholds=[0], suffix=""):
    """
    Visualize a generated fire front
    """
    X, Y, U = evaluate_model(model, device, z, grid_size)
    data_vector = data_vector.cpu().numpy()
    xy = data_vector[:, :2]

    _, ax = plt.subplots(figsize=(9, 9))

    # Prediction
    contour = ax.contourf(X, Y, U, levels=50, alpha=0.6, cmap="RdYlGn")
    plt.colorbar(contour, ax=ax, label="Signed level-set value")
    ax.contour(X, Y, U, levels=thresholds, linewidths=2.5, colors=["red"], zorder=2)

    # Observations
    ax.scatter(xy[:,0], xy[:,1], color="black", s=45, zorder=1, label="Observations")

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
    plt.plot(losses["anchor"], label="Anchor")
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

    # Setup rand seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Generate inputs
    data_vector = generate_curve()
    inside_vector, outside_vector = generate_anchor_vectors(data_vector)

    # Train model
    model = GenPINN().to(device)
    losses = train_model(model, device, data_vector, inside_vector, outside_vector)
    torch.save(model.state_dict(), f"{SAVE_ROOT}/{N_DATA}.pt")
    # checkpoint = torch.load(f"{SAVE_ROOT}/{N_DATA}.pt", weights_only=True)
    # model.load_state_dict(checkpoint)

    # Visualize results
    plot_loss(losses)
    # torch.manual_seed(123)
    z_tests = torch.randn(5, LATENT_DIM, device=device)
    for i, z_test in enumerate(z_tests):
        plot_result(model, device, z_test, data_vector, suffix=f"{N_DATA}_{i}")


if __name__ == "__main__":
    main()
