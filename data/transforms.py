from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_train_transform(img_size=(128, 128)):
    """
    Training transform with synthetic lighting/weather augmentation
    and channel-wise normalization for adverse-condition robustness.
    """
    return transforms.Compose([
        transforms.Resize(tuple(img_size)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform(img_size=(128, 128), from_numpy=False):
    """
    Deterministic evaluation/inference transform matching training normalization.
    """
    steps = []
    if from_numpy:
        steps.append(transforms.ToPILImage())
    steps.extend([
        transforms.Resize(tuple(img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(steps)
