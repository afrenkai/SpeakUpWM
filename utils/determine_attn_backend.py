import torch


def figure_out_backend() -> str:
    if not torch.cuda.is_available():
        return "sdpa"
    match torch.cuda.get_device_capability(torch.cuda.current_device())[0]:
        case 8 | 10 | 12:
            return "flex"
        case 9:
            return "flex_flash"
        case _:
            return "sdpa"


if __name__ == "__main__":
    print(figure_out_backend())
