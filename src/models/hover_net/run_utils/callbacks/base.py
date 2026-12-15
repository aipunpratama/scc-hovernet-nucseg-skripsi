import operator
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from misc.utils import center_pad_to_shape, cropping_center
from scipy.stats import mode as major_value
from sklearn.metrics import confusion_matrix


####
class BaseCallbacks(object):
    def __init__(self):
        self.engine_trigger = False

    def reset(self):
        pass

    def run(self, state, event):
        pass


####
class TrackLr(BaseCallbacks):
    """
    Add learning rate to tracking
    """

    def __init__(self, per_n_epoch=1, per_n_step=None):
        super().__init__()
        self.per_n_epoch = per_n_epoch
        self.per_n_step = per_n_step

    def run(self, state, event):
        # logging learning rate, decouple into another callback?
        run_info = state.run_info
        for net_name, net_info in run_info.items():
            lr = net_info["optimizer"].param_groups[0]["lr"]
            state.tracked_step_output["scalar"]["lr-%s" % net_name] = lr
        return


####
class ScheduleLr(BaseCallbacks):
    """Trigger all scheduler."""

    def __init__(self):
        super().__init__()

    def run(self, state, event):
        # logging learning rate, decouple into another callback?
        run_info = state.run_info
        for net_name, net_info in run_info.items():
            net_info["lr_scheduler"].step()
        return


####
class TriggerEngine(BaseCallbacks):
    def __init__(self, triggered_engine_name, nr_epoch=1):
        self.engine_trigger = True
        self.triggered_engine_name = triggered_engine_name
        self.triggered_engine = None
        self.nr_epoch = nr_epoch

    def run(self, state, event):
        self.triggered_engine.run(
            chained=True, nr_epoch=self.nr_epoch, shared_state=state
        )
        return


####
class PeriodicSaver(BaseCallbacks):
    """Must declare save dir first in the shared global state of the attached engine."""

    def __init__(self, per_n_epoch=1, per_n_step=None):
        super().__init__()
        self.per_n_epoch = per_n_epoch
        self.per_n_step = per_n_step

    def run(self, state, event):
        if not state.logging:
            return

        # Always save lightweight rolling checkpoint every epoch for --resume
        last_ckpt = {"epoch": state.curr_epoch, "run_info": {}}
        for net_name, net_info in state.run_info.items():
            net_checkpoint = {}
            for key, value in net_info.items():
                if key != "extra_info":
                    net_checkpoint[key] = value.state_dict()
            last_ckpt["run_info"][net_name] = net_checkpoint
        torch.save(last_ckpt, "%s/last_ckpt.tar" % state.log_dir)

        # TODO: add switch so that only one of [per_n_epoch / per_n_step] can run
        if state.curr_epoch % self.per_n_epoch != 0:
            return

        for net_name, net_checkpoint in last_ckpt["run_info"].items():
            torch.save(
                net_checkpoint,
                "%s/%s_epoch=%d.tar" % (state.log_dir, net_name, state.curr_epoch),
            )
        return


####
class ConditionalSaver(BaseCallbacks):
    """Must declare save dir first in the shared global state of the attached engine."""

    def __init__(self, metric_name, comparator=">="):
        super().__init__()
        self.metric_name = metric_name
        self.comparator = comparator

    def run(self, state, event):
        target_state = state.global_state if state.global_state is not None else state
        if not (state.logging or target_state.logging):
            return

        ops = {
            ">": operator.gt,
            "<": operator.lt,
            ">=": operator.ge,
            "<=": operator.le,
        }
        op_func = ops[self.comparator]
        if self.comparator == ">" or self.comparator == ">=":
            best_value = -float("inf")
        else:
            best_value = +float("inf")

        # json stat log file, update and overwrite
        with open(state.log_info["json_file"]) as json_file:
            json_data = json.load(json_file)

        for epoch, epoch_stat in json_data.items():
            if self.metric_name not in epoch_stat:
                continue
            epoch_value = epoch_stat[self.metric_name]
            if op_func(epoch_value, best_value):
                best_value = epoch_value

        current_epoch = str(target_state.curr_epoch)
        if current_epoch not in json_data or self.metric_name not in json_data[current_epoch]:
            return
        current_value = json_data[current_epoch][self.metric_name]
        if not op_func(current_value, best_value):
            return  # simply return because not satisfy

        print(
            f"[ConditionalSaver] New best {self.metric_name}={current_value:.4f} at epoch {current_epoch}"
        )
        for net_name, net_info in target_state.run_info.items():
            net_checkpoint = {}
            for key, value in net_info.items():
                if key != "extra_info":
                    net_checkpoint[key] = value.state_dict()
            torch.save(
                net_checkpoint,
                "%s/%s_best=[%s].tar" % (target_state.log_dir, net_name, self.metric_name),
            )
        return


####
class EarlyStopping(BaseCallbacks):
    """Stop training early when monitored validation metric stops improving."""

    def __init__(self, metric_name, mode="max", patience=20, min_delta=1e-4, min_epoch_frac=0.0):
        super().__init__()
        self.metric_name = metric_name
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.min_epoch_frac = float(min_epoch_frac)
        self.best_value = -float("inf") if mode == "max" else float("inf")
        self.wait = 0

    def reset(self):
        self.best_value = -float("inf") if self.mode == "max" else float("inf")
        self.wait = 0

    def restore_from_json(self, json_file_path):
        """Reconstruct best_value and wait from existing stats.json when resuming."""
        self.reset()
        try:
            with open(json_file_path, "r") as f:
                json_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        for ep in sorted((int(k) for k in json_data.keys())):
            val = json_data[str(ep)].get(self.metric_name)
            if val is None:
                continue
            val = float(val)
            improved = (
                val > self.best_value + self.min_delta
                if self.mode == "max"
                else val < self.best_value - self.min_delta
            )
            if improved:
                self.best_value = val
                self.wait = 0
            else:
                self.wait += 1

    def run(self, state, event):
        target_state = state.global_state if state.global_state is not None else state
        if self.patience <= 0 or not (state.logging or target_state.logging):
            return
        if target_state.curr_epoch <= 1:
            self.reset()
        current_epoch = str(target_state.curr_epoch)
        with open(state.log_info["json_file"]) as json_file:
            json_data = json.load(json_file)
        if current_epoch not in json_data or self.metric_name not in json_data[current_epoch]:
            return

        current_value = float(json_data[current_epoch][self.metric_name])
        improved = (
            current_value > self.best_value + self.min_delta
            if self.mode == "max"
            else current_value < self.best_value - self.min_delta
        )
        if improved:
            self.best_value = current_value
            self.wait = 0
        else:
            self.wait += 1
            total_epochs = getattr(target_state, "nr_epochs", 0) or 0
            min_epoch = int(round(total_epochs * self.min_epoch_frac))
            if self.wait >= self.patience and target_state.curr_epoch >= min_epoch:
                print(
                    f"[EarlyStopping] No improvement in {self.metric_name} for {self.patience} epochs "
                    f"(best={self.best_value:.4f}, epoch={target_state.curr_epoch}). Triggering stop."
                )
                target_state.should_stop = True
        return


####
class AccumulateRawOutput(BaseCallbacks):
    def __init__(self, max_viz_samples=8):
        super().__init__()
        self.max_viz_samples = max_viz_samples

    def run(self, state, event):
        accumulated_output = state.epoch_accumulated_output

        # Accumulate streaming stats when provided (avoids buffering 1+ GB of arrays in RAM)
        step_stats = state.step_output.get("stats")
        if step_stats is not None:
            acc_stats = accumulated_output.setdefault("_stats", {})
            for k, v in step_stats.items():
                if k in acc_stats:
                    acc_stats[k] = acc_stats[k] + v
                else:
                    acc_stats[k] = v.copy() if isinstance(v, np.ndarray) else v

        step_output = state.step_output.get("raw")
        if step_output is None:
            return

        for key, step_value in step_output.items():
            if step_stats is not None:
                cur = accumulated_output.get(key, [])
                remaining = self.max_viz_samples - len(cur)
                if remaining <= 0:
                    continue
                accumulated_output.setdefault(key, []).extend(
                    [np.array(x, copy=True) for x in list(step_value)[:remaining]]
                )
            else:
                if key in accumulated_output:
                    accumulated_output[key].extend(list(step_value))
                else:
                    accumulated_output[key] = list(step_value)
        return


####
class ScalarMovingAverage(BaseCallbacks):
    """Calculate the running average for all scalar output of 
    each runstep of the attached RunEngine."""

    def __init__(self, alpha=0.95):
        super().__init__()
        self.alpha = alpha
        self.tracking_dict = {}

    def run(self, state, event):
        # TODO: protocol for dynamic key retrieval for EMA
        step_output = state.step_output["EMA"]

        for key, current_value in step_output.items():
            if key in self.tracking_dict:
                old_ema_value = self.tracking_dict[key]
                # calculate the exponential moving average
                new_ema_value = (
                    old_ema_value * self.alpha + (1.0 - self.alpha) * current_value
                )
                self.tracking_dict[key] = new_ema_value
            else:  # init for variable which appear for the first time
                new_ema_value = current_value
                self.tracking_dict[key] = new_ema_value

        state.tracked_step_output["scalar"] = self.tracking_dict
        return


####
class ProcessAccumulatedRawOutput(BaseCallbacks):
    def __init__(self, proc_func, per_n_epoch=1):
        # TODO: allow dynamically attach specific procesing for `type`
        super().__init__()
        self.per_n_epoch = per_n_epoch
        self.proc_func = proc_func

    def run(self, state, event):
        current_epoch = state.curr_epoch
        # if current_epoch % self.per_n_epoch != 0: return
        raw_data = state.epoch_accumulated_output
        track_dict = self.proc_func(raw_data)
        # update global shared states
        state.tracked_step_output = track_dict
        return


####
class VisualizeOutput(BaseCallbacks):
    def __init__(self, proc_func, per_n_epoch=1):
        super().__init__()
        # TODO: option to dump viz per epoch or per n step
        self.per_n_epoch = per_n_epoch
        self.proc_func = proc_func

    def run(self, state, event):
        current_epoch = state.curr_epoch
        raw_output = state.step_output["raw"]
        viz_image = self.proc_func(raw_output)
        state.tracked_step_output["image"]["output"] = viz_image
        return
