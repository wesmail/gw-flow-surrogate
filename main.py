# PyTorch imports
import torch

# PyTorch Lightning imports
from lightning.pytorch.cli import LightningCLI

from models.lightning_module import GWFlowSurrogateLit
from datasets.datamodule import WaveformDataModule


class CLI(LightningCLI):
  """LightningCLI plus ``--init_weights``: start ``fit`` from a checkpoint's weights only.

  Unlike ``--ckpt_path`` (which resumes a run: optimizer, schedule, step count
  and, in recent Lightning versions, the stored hyper-parameters), this takes
  ONLY the weights. Optimizer, schedule and every setting come from the
  configs and the command line: a fine-tuning run.
  """

  def add_arguments_to_parser(self, parser) -> None:
    parser.add_argument("--init_weights", type=str, default="",
                        help="checkpoint whose weights initialise the model (fine-tuning)")

  def before_fit(self) -> None:
    path = self.config.fit.init_weights
    if path:
      source = type(self.model).load_from_checkpoint(path, map_location="cpu")
      self.model.load_state_dict(source.state_dict())
      print(f"fine-tuning: weights from {path}; optimizer, schedule and settings start fresh")


def cli_main() -> None:
  """Entry point: python main.py fit -c configs/stage1.yaml"""
  CLI(
    GWFlowSurrogateLit,
    WaveformDataModule,
    save_config_callback=None,
  )


if __name__ == "__main__":
  torch.set_float32_matmul_precision("medium")
  cli_main()
