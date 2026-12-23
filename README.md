# SpeakUP: An Audiovsual World Model


## Getting Started
You are STRONGLY encouraged to use `uv` as your package manager [link here](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer)

Files here are split into `Demo` files (which are meant for the demo) and `SpeakUp` (which contain config yamls and other data for training/fine-tuning this model
model yourself. 

Where possible, the management of gpu-specific dependencies is automated via `environments.sh`, but generally advised to use `cuda 12.9+` and a GPU with compute capability
of 80 or higher ([what does that mean?](https://developer.nvidia.com/cuda/gpus))

## Deployment:
Deployment is done via 1xH100 on Modal. For convenience, a script has been provided to deploy the app to a modal workspace. However, the `SPEAKUP_AUTH_XID` has been established
in our workspace, so in our case you need to `export` this prior to running the script. The XID is a modal secret, so when running this you can generate this in your workspace and add it. 
The base model, world model, and policy are all located under [this huggingface organization](https://huggingface.co/SpeakUpWM), and exported in the shell script provided, but can easily be overridden.

## Training
Training was performed on 8xA100, but small steps were also tested on 2xRTX6000 Blackwell and 8xH200 to ensure stability on newer architectures. Standard DDP was used, with the code here and shell scripts here. 
Adapt them as needed for your environments. Data download scripts are not provided, but placeholders are instead put in `Speakup/configs` in order to allow for the reproduction of our results, once one obtains the training datasets.
All hyperparameters were chosen either on prior literature or via small grid searches and ablations. 

## Other notes:

Optimizer used for training was the `Dion3` optimizer [linked here](https://github.com/microsoft/dion), but using Artem's implementation on the Ampere family of GPUs where possible [linked here](https://github.com/afrenkai/Gram-Newton-Schulz-Ampere). Non-matrix parameters still fall back to AdamW. This requires the installation of the `gram-newton-schulz-ampere` package, which means this cannot be installed on Windows machines. For optimizer-specific issues, refer to that package, or contact Artem at `agf6353@nyu.edu`. Other training instability issues can be due to Blackwell, learning rate, or certain bugs/mismatches with packages which were not tested. Most of this does also need a functioning installation of ffmpeg, which is wrapped by TorchCodec which recently underwent a major rewrite so not all behavior may be compatible.

## GPU Specific Details

On `sm90+`, we use Flash-Attention 4 in both training and inference, and torch compile where possible. We use `Flex Attention`'s `BlockMask` for all self-attention (alongside its flex attention triton kernels to speed up training). On lower hardwares, we defer to just Flex's kernels since FA4 has no CuTEDSL implementations. This is passed in `world_model`'s `Attention` class under `device`.  

Lines 190 to 192 also automatically detect the compute capability of the device and determine the attention backend to use. Due to issues reported with Blackwell, we do not use FA4 on Blackwell but it is an open area of improvement. 
