import matplotlib.pyplot as plt
import random
from inspect_dataset import train_dataset

# make sample selection reproducible
random.seed(42)

classes = train_dataset.classes

fig, axes = plt.subplots(
    len(classes),
    5, 
    figsize = (12, 18)
)


for class_idx, class_name in enumerate(classes):
    
    # find indices belonging to this class
    indices = [
        i for i, label in enumerate(train_dataset.targets)
        if label == class_idx
    ]
    
    # select 5 random images
    selected_indices = random.sample(indices, 5)
    
    for col, image_idx in enumerate(selected_indices):
        image, label = train_dataset[image_idx]
        
        # convert CHW to HWC for matplotlib
        image = image.permute(1, 2, 0)
        
        axes[class_idx, col].imshow(image)
        axes[class_idx, col].axis("off")
        
        
        if col == 0:
            axes[class_idx, col].set_ylabel(class_name)
            
            
plt.tight_layout()
plt.show()