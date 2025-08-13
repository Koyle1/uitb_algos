import torch
import torch.nn.functional as F

def world_model_loss(rssm, obs_decoder, rew_predictor,
                     obs_seq, act_seq, rew_seq,
                     kl_scale=1.0, free_nats=3.0,
                     img_scale=1.0, rew_scale=1.0):
    """
    obs_seq: (B, T, C, H, W)
    act_seq: (B, T, action_dim)
    rew_seq: (B, T) rewards

    Returns: loss, metrics_dict
    """
    # 1. RSSM forward pass to get priors/posteriors
    rssm_out = rssm.observe(obs_seq, act_seq)
    h_seq = rssm_out['h']           # (B, T, deter_dim)
    z_seq = rssm_out['z']           # (B, T, stoch_dim)
    prior_mean = rssm_out['prior_mean']
    prior_std = rssm_out['prior_std']
    post_mean = rssm_out['post_mean']
    post_std = rssm_out['post_std']

    B, T = h_seq.shape[:2]

    # Flatten batch+time for decoders
    h_flat = h_seq.reshape(B*T, -1)
    z_flat = z_seq.reshape(B*T, -1)

    obs_target = obs_seq.reshape(B*T, *obs_seq.shape[2:])
    rew_target = rew_seq.reshape(B*T)

    # 2. Reconstruction loss for observations
    obs_pred = obs_decoder(h_flat, z_flat)
    img_loss = F.mse_loss(obs_pred, obs_target, reduction='mean')

    # 3. Reward prediction loss
    rew_pred = rew_predictor(h_flat, z_flat)
    rew_loss = F.mse_loss(rew_pred, rew_target, reduction='mean')

    # 4. KL divergence (posterior || prior)
    kl = rssm.kl_normal(post_mean, post_std, prior_mean, prior_std)  # (B, T)
    kl = torch.mean(torch.clamp(kl, min=free_nats))  # free nats trick

    # 5. Total loss
    total_loss = img_scale * img_loss + rew_scale * rew_loss + kl_scale * kl

    metrics = {
        'img_loss': img_loss.item(),
        'rew_loss': rew_loss.item(),
        'kl_loss': kl.item(),
        'total_loss': total_loss.item()
    }
    return total_loss, metrics