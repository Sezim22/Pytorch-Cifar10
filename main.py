from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from fastapi.openapi.utils import status_code_ranges
from torchvision import transforms
import torch.nn as nn
from PIL import Image


class_name = ['airplane',
 'automobile',
 'bird',
 'cat',
 'deer',
 'dog',
 'frog',
 'horse',
 'ship',
 'truck']

class CIFAR10(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), #32*32
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), #16*16
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), #8*8
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second  = nn.Sequential(
        nn.Flatten(), #4*4
        nn.Linear(128*4*4, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
  def forward(self, img):
    img = self.first(img)
    img = self.second(img)
    return img

transform = transforms.Compose([
      transforms.Grayscale(num_output_channels=3),
      transforms.Resize((32, 32)),
      transforms.ToTensor()
  ])

check_image_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CIFAR10()
model.load_state_dict(torch.load('modelcifar (1).pth', map_location=device))
model.to(device)
model.eval()




@check_image_app.post('/predict')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='File not found')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_tensor)
            result = pred.argmax(dim=1).item()
        return {'class', class_name[result]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    uvicorn.run(check_image_app, host='127.0.0.1', port=9000)



