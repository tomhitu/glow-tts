import os
import json
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data_utils import TextMelLoader, TextMelCollate
import models
import commons
import utils
from text.symbols import symbols

global_step = 0


def main():
  assert torch.cuda.is_available(), "CPU training is not allowed."

  hps = utils.get_hparams()
  train_and_eval(hps)


def train_and_eval(hps):
  global global_step
  logger = utils.get_logger(hps.model_dir)
  logger.info(hps)
  utils.check_git_hash(hps.model_dir)

  writer = SummaryWriter(log_dir=hps.model_dir)
  writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

  torch.manual_seed(hps.train.seed)
  rank = 0  # single GPU index

  train_dataset = TextMelLoader(hps.data.training_files, hps.data)
  collate_fn = TextMelCollate(1)
  train_loader = DataLoader(train_dataset, num_workers=4, shuffle=True,
                            batch_size=hps.train.batch_size, pin_memory=True,
                            drop_last=True, collate_fn=collate_fn)

  val_dataset = TextMelLoader(hps.data.validation_files, hps.data)
  val_loader = DataLoader(val_dataset, num_workers=4, shuffle=False,
                          batch_size=hps.train.batch_size, pin_memory=True,
                          drop_last=True, collate_fn=collate_fn)

  generator = models.FlowGenerator(
      n_vocab=len(symbols) + getattr(hps.data, "add_blank", False),
      out_channels=hps.data.n_mel_channels,
      **hps.model).cuda(rank)

  optimizer_g = commons.Adam(generator.parameters(), scheduler=hps.train.scheduler,
                              dim_model=hps.model.hidden_channels, warmup_steps=hps.train.warmup_steps,
                              lr=hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)

  epoch_str = 1
  global_step = 0
  try:
    _, _, _, epoch_str = utils.load_checkpoint(utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), generator, optimizer_g)
    epoch_str += 1
    optimizer_g.step_num = (epoch_str - 1) * len(train_loader)
    optimizer_g._update_learning_rate()
    global_step = (epoch_str - 1) * len(train_loader)
  except:
    pass

  for epoch in range(epoch_str, hps.train.epochs + 1):
    train(rank, epoch, hps, generator, optimizer_g, train_loader, logger, writer)
    evaluate(rank, epoch, hps, generator, optimizer_g, val_loader, logger, writer_eval)
    utils.save_checkpoint(generator, optimizer_g, hps.train.learning_rate, epoch, os.path.join(hps.model_dir, "G_{}.pth".format(epoch)))

def train(rank, epoch, hps, generator, optimizer_g, train_loader, logger, writer):
  global global_step
  generator.train()

  for batch_idx, (x, x_lengths, y, y_lengths) in enumerate(train_loader):
    x, x_lengths = x.cuda(rank, non_blocking=True), x_lengths.cuda(rank, non_blocking=True)
    y, y_lengths = y.cuda(rank, non_blocking=True), y_lengths.cuda(rank, non_blocking=True)

    optimizer_g.zero_grad()
    (z, z_m, z_logs, logdet, z_mask), (x_m, x_logs, x_mask), (attn, logw, logw_) = generator(x, x_lengths, y, y_lengths, gen=False)
    l_mle = commons.mle_loss(z, z_m, z_logs, logdet, z_mask)
    l_length = commons.duration_loss(logw, logw_, x_lengths)
    loss_g = l_mle + l_length

    loss_g.backward()
    grad_norm = commons.clip_grad_value_(generator.parameters(), 5)
    optimizer_g.step()

    if batch_idx % hps.train.log_interval == 0 or batch_idx % 3 == 0:
      (y_gen, *_), *_ = generator(x[:1], x_lengths[:1], gen=True)
      logger.info(f"Train Epoch: {epoch} [{batch_idx * len(x)}/{len(train_loader.dataset)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss_g.item():.6f}")
      logger.info([x.item() for x in [l_mle, l_length]] + [global_step, optimizer_g.get_lr()])

      scalar_dict = {"loss/g/total": loss_g, "learning_rate": optimizer_g.get_lr(), "grad_norm": grad_norm,
                     "loss/g/mle": l_mle, "loss/g/length": l_length}
      utils.summarize(
        writer=writer,
        global_step=global_step,
        images={"y_org": utils.plot_spectrogram_to_numpy(y[0].data.cpu().numpy()),
                "y_gen": utils.plot_spectrogram_to_numpy(y_gen[0].data.cpu().numpy()),
                "attn": utils.plot_alignment_to_numpy(attn[0, 0].data.cpu().numpy())},
        scalars=scalar_dict)

      # writer.add_scalar("loss/g/total", loss_g.item(), global_step)

    global_step += 1

  logger.info(f"====> Epoch: {epoch}")

def evaluate(rank, epoch, hps, generator, optimizer_g, val_loader, logger, writer_eval):
  global global_step
  generator.eval()
  losses_tot = []
  with torch.no_grad():
    for batch_idx, (x, x_lengths, y, y_lengths) in enumerate(val_loader):
      x, x_lengths = x.cuda(rank, non_blocking=True), x_lengths.cuda(rank, non_blocking=True)
      y, y_lengths = y.cuda(rank, non_blocking=True), y_lengths.cuda(rank, non_blocking=True)

      (z, z_m, z_logs, logdet, z_mask), (x_m, x_logs, x_mask), (attn, logw, logw_) = generator(x, x_lengths, y, y_lengths, gen=False)
      l_mle = commons.mle_loss(z, z_m, z_logs, logdet, z_mask)
      l_length = commons.duration_loss(logw, logw_, x_lengths)
      loss_g = l_mle + l_length

      if batch_idx == 0:
        losses_tot = [l_mle, l_length]
      else:
        losses_tot = [x + y for (x, y) in zip(losses_tot, [l_mle, l_length])]

      if batch_idx % hps.train.log_interval == 0:
        logger.info(f"Eval Epoch: {epoch} [{batch_idx * len(x)}/{len(val_loader.dataset)} ({100. * batch_idx / len(val_loader):.0f}%)]\tLoss: {loss_g.item():.6f}")
        logger.info([x.item() for x in [l_mle, l_length]])

  losses_tot = [x / len(val_loader) for x in losses_tot]
  loss_tot = sum(losses_tot)
  scalar_dict = {"loss/g/total": loss_tot, "loss/g/mle": losses_tot[0], "loss/g/length": losses_tot[1]}
  utils.summarize(writer=writer_eval, global_step=global_step, scalars=scalar_dict)
  logger.info(f"====> Epoch: {epoch}")


if __name__ == "__main__":
  main()
