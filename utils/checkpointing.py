from pathlib import Path

def find_latest(ckpt_dir):

    ckpt_dir = Path(ckpt_dir)

    if not ckpt_dir.exists():

        return None

    checkpoints = []

    for path in ckpt_dir.glob("epoch_*"):

        if not path.is_dir():

            continue

        try:

            epoch = int(path.name.split("_")[1])
            checkpoints.append((epoch, path))

        except (ValueError,IndexError):

            continue

    return max(checkpoints,key=lambda x: x[0])[1] if checkpoints else None


def save_checkpoint(accelerator,ckpt_dir,epoch):

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True,exist_ok=True)
    checkpoint_path = ckpt_dir / f"epoch_{epoch}"
    accelerator.save_state(str(checkpoint_path))


def load_checkpoint(accelerator,ckpt_dir):

    latest = find_latest(ckpt_dir)

    if latest is None:
        
        return 0

    accelerator.load_state(str(latest))

    return int(latest.name.split("_")[1]) + 1