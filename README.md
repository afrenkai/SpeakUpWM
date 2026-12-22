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

