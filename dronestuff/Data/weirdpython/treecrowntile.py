from deepforest import main
import matplotlib.pyplot as plt
import torch
import multiprocessing
from PIL import Image 
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder


model = main.deepforest()
model.use_release()

threadworkers = 1
#torch.set_num_threads(threadworkers)

# import warnings
# warnings.filterwarnings("ignore", ".*does not have many workers.*")
# warnings.filterwarnings("ignore", ".*Cannot set number of intraop threads.*")

multiprocessing.set_start_method('fork')

# if __name__ == '__main__':
#    from multiprocessing import freeze_support
   #multiprocessing.set_start_method('fork')
multiprocessing.freeze_support()


# Define the transformations to apply to the images
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    # Add more transformations if needed
])


data_path = "/Users/aidanbrown/Desktop/drone_path_test"


dataset = ImageFolder(root=data_path, transform=transform)

# Create a DataLoader for batching and parallel data loading
dataloader = DataLoader(dataset)

image_path = "/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/NEWDRONE.jpg"


class ImageDataset(Dataset):
    def __init__(self, image_path, transform=None):
        self.image_path = image_path
        self.transform = transform
        num_workers = 0

    def __len__(self):
        return 1

    def __getitem__(self, index):
        image = Image.open(self.image_path)

        if self.transform is not None:
            image = self.transform(image)

        return image

#torch.set_num_threads = threadworkers
dataset = image_path

#dataloader = DataLoader(dataset, num_workers=threadworkers)
print ('working')
#image_path = "/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/NEWDRONE.jpg"
#dataset = ImageDataset(image_path)

#num_workers = 8
#dataloader = DataLoader(dataset, num_workers=num_workers)


tile_path = '/Users/aidanbrown/Documents/dev/dronestuff/dronestuff/NEWDRONE.jpg'


predicted_raster = model.predict_tile(tile_path, return_plot=True)

plt.imshow(predicted_raster)
plt.show()





#csv_file = ("testfile_deepforest.csv")
#boxes = model.predict_file(csv_file=csv_file, root_dir = os.path.dirname(csv_file),savedir=".")
