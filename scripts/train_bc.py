import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from src.model import ActorCritic
from src.training import BCTrainer, DataStreamer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/tenhou")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/bc_latest.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_hours", type=float, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = ActorCritic(input_dim=7310, num_actions=82)
    trainer = BCTrainer(model, lr=args.lr, device=device)

    start_epoch = 0

    streamer = DataStreamer(data_dir=args.data, batch_size=args.batch_size)

    if args.resume:
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.exists():
            start_epoch, _, _ = trainer.load_checkpoint(str(ckpt_path))
            print(f"Resumed from epoch {start_epoch}")

    max_seconds = args.max_hours * 3600 if args.max_hours > 0 else float("inf")
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        resumed = (args.resume and epoch == start_epoch)
        batches = streamer.get_batches(resume=resumed)

        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for obs_np, actions_np, masks_np in batches:
            obs = torch.from_numpy(obs_np).to(device)
            actions = torch.from_numpy(actions_np).to(device)
            masks = torch.from_numpy(masks_np).to(device)

            trainer.model.train()
            logits, _ = trainer.model(obs, mask=masks)
            loss = torch.nn.functional.cross_entropy(logits, actions)

            trainer.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0)
            trainer.optimizer.step()

            preds = logits.argmax(dim=-1)
            mask_ok = masks.gather(-1, actions.unsqueeze(-1)).squeeze(-1) > 0
            correct = ((preds == actions) & mask_ok).sum().item()
            valid = mask_ok.sum().item()
            acc = correct / valid if valid > 0 else 0

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

            if num_batches % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch+1}/{args.epochs} | batch {num_batches} | "
                      f"loss={total_loss/num_batches:.4f} acc={total_acc/num_batches:.4f} | "
                      f"{elapsed/60:.1f}min")

            elapsed = time.time() - start_time
            if elapsed > max_seconds:
                trainer.save_checkpoint(args.checkpoint, epoch, 0)
                print(f"\nTime limit reached at epoch {epoch+1}, batch {num_batches}")
                print(f"Resume: python train_bc.py --resume")
                return

        avg_loss = total_loss / max(num_batches, 1)
        avg_acc = total_acc / max(num_batches, 1)
        print(f"Epoch {epoch+1} complete: loss={avg_loss:.4f} acc={avg_acc:.4f}")

        trainer.save_checkpoint(args.checkpoint, epoch + 1, 0)
        torch.save(model.state_dict(), f"checkpoints/bc_epoch{epoch+1}.pt")
        streamer.reset_epoch()

        elapsed = time.time() - start_time
        if elapsed > max_seconds:
            print(f"\nTime limit reached after epoch {epoch+1}")
            print(f"Resume: python train_bc.py --resume")
            return

    print("BC training complete!")


if __name__ == "__main__":
    main()
