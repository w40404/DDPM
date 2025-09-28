import torch
import gc
import os
from datetime import datetime
from tools import (
    get,
    make_a_grid_based_cv2_npy,
    frames2vid_for_cv2frames,
    cv2_to_pil,
    make_a_grid_based_PIL_npy,
)
from torchmetrics import MeanMetric
from tqdm import tqdm
from torch.amp.autocast_mode import autocast
from IPython.display import display


class Diffusion_setting:
    """
    Get all settings of DDPM model
    """

    def __init__(
        self, num_diffusion_timesteps=1000, img_shape=(3, 64, 64), device="cpu"
    ):
        self.num_diffusion_timesteps = num_diffusion_timesteps
        self.img_shappe = img_shape
        self.device = device

        self.initialize()

    def initialize(self):
        self.betas = self.get_betas()
        self.alphas = 1 - self.betas
        self.one_by_sqrt_alpha_s = 1.0 / torch.sqrt(self.alphas)
        self.sqrt_beta_s = torch.sqrt(self.betas)

        self.alphas_cumulative = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cumlative = torch.sqrt(self.alphas_cumulative)
        self.sqrt_one_minus_alpha_cumulative = torch.sqrt(1 - self.alphas_cumulative)

    def get_betas(self):
        scale = 1000 / self.num_diffusion_timesteps
        beta_start = scale * 1e-4
        beta_end = scale * 0.2
        return torch.linspace(
            beta_start,
            beta_end,
            self.num_diffusion_timesteps,
            dtype=torch.float32,
            device=self.device,
        )


def forward_diffusion(DS: Diffusion_setting, X_0: torch.Tensor, timestep: torch.Tensor):
    eps = torch.rand_like(X_0)  # [B,C,H,W]
    mean = (
        get(x=DS.sqrt_alpha_cumlative, id=timestep) * X_0
    )  # [B,1,1,1]*[B,C,H,W]=[B,C,H,W]
    std_dev = get(x=DS.sqrt_one_minus_alpha_cumulative, id=timestep)
    sample = mean + std_dev * eps
    return sample, eps


def train_one_epoch(
    model,
    DS,
    dataloader,
    optimizer,
    loss_scaler,
    loss_fn,
    epoch,
    total_epochs,
    timesteps,
    device,
):
    loss_record = MeanMetric()
    model.train()

    with tqdm(total=len(dataloader), dynamic_ncols=True, desc="Train_one_epoch") as tq:
        tq.set_description(f"Train :: Epoch: {epoch}/{total_epochs}")

        for X_0_batch, _ in dataloader:
            tq.update(1)

            batch_timesteps = torch.randint(
                low=1, high=timesteps, size=(X_0_batch.shape[0],), device=device
            )

            X_t_batch, real_noise = forward_diffusion(DS, X_0_batch, batch_timesteps)

            with autocast("cuda"):
                Pred_noise = model(X_t_batch, batch_timesteps)
                loss = loss_fn(real_noise, Pred_noise)

            optimizer.zero_grad(set_to_none=True)
            loss_scaler.scale(loss).backward()

            loss_scaler.step(optimizer)
            loss_scaler.update()

            loss_value = loss.detach().item()
            loss_record.update(loss_value)
            tq.set_postfix_str(s=f"Loss: {loss_value:.4f}")

        mean_loss = loss_record.compute().item()
        tq.set_postfix_str(s=f"Epoch Loss: {mean_loss:.4f}")

    return mean_loss


def Denoising_onestep(
    model,
    DS: Diffusion_setting,
    X_t: torch.Tensor,
    timestep: torch.Tensor,
    start_at_T=False,
):
    eps = torch.rand_like(X_t) if not start_at_T else torch.zeros_like(X_t)
    pred_noise = model(X_t, timestep)

    beta_t = get(DS.betas, timestep)
    one_by_sqrt_alpha_t = get(DS.one_by_sqrt_alpha_s, timestep)
    sqrt_one_minus_alpha_cumulative_t = get(
        DS.sqrt_one_minus_alpha_cumulative, timestep
    )
    mean = one_by_sqrt_alpha_t * (
        X_t - (beta_t / sqrt_one_minus_alpha_cumulative_t) * pred_noise
    )
    var = get(DS.sqrt_beta_s, timestep)

    X_t_minus_one = mean + var * eps
    return X_t_minus_one


@torch.inference_mode()
def reverse_diffusion(
    model,
    DS,
    timesteps=1000,
    img_shape=(3, 64, 64),
    num_images=5,
    nrow=8,
    device="cpu",
    save_path="./result.png",
    generate_video=True,
):
    X_T = torch.randn((num_images, *img_shape), device=device)
    x_t = X_T

    model.eval()

    if generate_video:
        frames_list = []

    for time_step in tqdm(
        iterable=reversed(range(1, timesteps)),
        total=timesteps - 1,
        dynamic_ncols=False,
        desc="Sampling :: ",
        position=0,
    ):

        timesteps_batch = (
            torch.ones(num_images, dtype=torch.long, device=device) * time_step
        )
        x_t = Denoising_onestep(
            model,
            DS,
            x_t,
            timesteps_batch,
            start_at_T=True if time_step == 1 else False,
        )

        if generate_video:
            grid_cv2_npy = make_a_grid_based_cv2_npy(x_t, nrow=nrow)
            frames_list.append(grid_cv2_npy)

    if generate_video:  # Generate and save video of the entire reverse process
        frames2vid_for_cv2frames(frames_list, save_path)
        # Display the image at the final timestep of the reverse process.
        pil_image = cv2_to_pil(frames_list[-1])  # PIL format
        display(pil_image)
        return None

    else:  # Display and save the image at the final timestep of the reverse process.
        pil_image = make_a_grid_based_PIL_npy(x_t, nrow=nrow)
        pil_image.save(save_path, format=save_path[-3:].upper())  # save PIL image
        display(pil_image)  # show PIL image
        return None


def train(
    model,
    sd,
    dataloader,
    optimizer,
    scaler,
    loss_fn,
    img_shape,
    total_epochs,
    timesteps,
    log_dir,
    checkpoint_dir,
    generate_video=False,
    device="cpu",
    checkpoint_name="ddpm.tar",
    seed=42,
):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    ext = ".mp4" if generate_video else ".png"

    for epoch in range(1, total_epochs + 1):
        torch.cuda.empty_cache()
        gc.collect()

        # Algorithm 1: Training
        train_one_epoch(
            model,
            sd,
            dataloader,
            optimizer,
            scaler,
            loss_fn,
            epoch,
            total_epochs=total_epochs,
            timesteps=timesteps,
            device=device,
        )

        if epoch % 5 == 0:
            save_path = os.path.join(log_dir, f"{epoch}{ext}")

            # Algorithm 2: Sampling
            reverse_diffusion(
                model,
                sd,
                timesteps=timesteps,
                img_shape=img_shape,
                num_images=32,
                generate_video=generate_video,
                save_path=save_path,
                device=device,
            )

            # clear_output()
            checkpoint_dict = {
                "opt": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "model": model.state_dict(),
            }
            torch.save(checkpoint_dict, os.path.join(checkpoint_dir, checkpoint_name))
            del checkpoint_dict


def inference(
    model,
    sd,
    img_shape,
    num_images=64,
    timesteps=1000,
    nrow=8,
    log_dir="inference_results",
    generate_video=False,
    device="cpu",
):

    os.makedirs(log_dir, exist_ok=True)
    ext = ".mp4" if generate_video else ".png"

    filename = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}{ext}"

    save_path = os.path.join(log_dir, filename)

    reverse_diffusion(
        model,
        sd,
        num_images=num_images,
        generate_video=generate_video,
        save_path=save_path,
        timesteps=timesteps,
        img_shape=img_shape,
        device=device,
        nrow=nrow,
    )
    print("save_path:", save_path)
