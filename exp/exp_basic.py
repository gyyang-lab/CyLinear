"""Base experiment class: device selection and model construction."""

import os

import torch


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError

    def _acquire_device(self):
        """Select the device.

        The scripts set CUDA_VISIBLE_DEVICES to the chosen GPU before Python
        starts, so the process sees that GPU as cuda:0. If the variable is not
        set, it is filled from --gpu (or --devices with --use_multi_gpu). This
        happens before CUDA is initialised. Without a usable GPU, the run falls
        back to the CPU.
        """
        if self.args.use_gpu:
            if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
                os.environ["CUDA_VISIBLE_DEVICES"] = (
                    self.args.devices if self.args.use_multi_gpu else str(self.args.gpu))
            if torch.cuda.is_available():
                visible = os.environ["CUDA_VISIBLE_DEVICES"]
                print(f"[device] Use GPU: CUDA_VISIBLE_DEVICES={visible}")
                return torch.device("cuda:0")
            print("[device] No CUDA device available, falling back to CPU")
            self.args.use_gpu = 0
            self.args.use_multi_gpu = 0
        print("[device] Use CPU")
        return torch.device("cpu")
