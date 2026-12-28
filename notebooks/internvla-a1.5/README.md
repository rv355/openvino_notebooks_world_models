# Robot manipulation with InternVLA-A1.5 and OpenVINO

[InternVLA-A1.5](https://huggingface.co/InternRobotics/InternVLA-A1.5-base) ([paper](https://arxiv.org/abs/2607.04988),
[code](https://github.com/InternRobotics/InternVLA-A-series)) is a Vision-Language-Action (VLA) policy for robot
manipulation. Given the robot's camera images, its current joint state and an instruction such as *"open the top
drawer"*, it predicts a chunk of the next 50 robot actions.

The policy has three parts:

* **A Qwen3.5-2B vision-language model** reads the camera images, the instruction and the tokenized robot state.
  It is a hybrid of Gated DeltaNet (linear-attention) and full-attention layers, and only its full-attention keys
  and values are passed on.
* **An action expert**, a smaller Qwen3.5 model, first encodes 50 learnable *foresight* tokens, trained with a
  video model to anticipate how the scene will change.
* **A flow-matching sampler** denoises a `[50, 32]` action chunk over 10 Euler steps; the chunk is then
  unnormalized into joint and gripper targets for the robot.

```
  camera images ──► Qwen3.5 vision encoder ──► image tokens ──┐
  instruction + robot state ──► prompt tokens ────────────────┼──► Qwen3.5-2B ──► K/V of 6 full-attention layers
                                                                                                   │
                       noise [50, 32] ──► action expert: 50 foresight tokens, then 10 Euler steps ◄┘
                                                         │
                                                         ▼
                                       action chunk [50, 32] ──► unnormalize ──► 50 robot actions
```

## Notebook contents

The tutorial consists of the following steps:

- Install requirements
- Generate a PyTorch reference on a fixed sample observation
- Convert the policy to three OpenVINO IRs: vision encoder, prefix encoder and action head
- Predict an action chunk with OpenVINO, without PyTorch, and run the policy in a control loop
- Validate each stage against the PyTorch reference

In this demonstration you provide two camera images, the robot state and an instruction, and the policy returns
the next 50 joint and gripper targets of a Franka arm.

## Requirements

- OpenVINO 2026.4 or newer
- `transformers==5.2.0` (pinned — the upstream InternVLA-A1.5 code ships a modified Qwen3.5 modeling file written
  for this version)
- About 32 GB of RAM and 25 GB of free disk space
- The InternVLA-A1.5-base and Qwen3.5-2B checkpoints under `pretrained/` and the
  [InternVLA-A-series](https://github.com/InternRobotics/InternVLA-A-series) reference code (all downloaded at pinned
  revisions by the notebook via `download_checkpoints.py`)

The InternVLA-A1.5 checkpoint and code are released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which does not allow commercial use.

## Installation instructions
This is a self-contained example that relies solely on its own code.</br>
We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/internvla-a1.5/README.md" />
