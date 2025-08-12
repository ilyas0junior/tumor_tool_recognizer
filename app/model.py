import torch.nn as nn
import torch.nn.functional as F

class TumorRiskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 64 * 64, 128)  # Adjusted for 256x256 input
        self.fc_risk = nn.Linear(128, 1)  # Risk score (0-1)
        self.fc_stage = nn.Linear(128, 4)  # Stage classification (0-3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        risk = torch.sigmoid(self.fc_risk(x))  # Malignancy probability
        stage = F.softmax(self.fc_stage(x), dim=1)  # Tumor stage
        return risk, stage

def update_model(self, correction_data):
    """Retrain model with doctor's corrections"""
    optimizer = torch.optim.Adam(self.parameters())
    criterion = nn.BCELoss()  # For risk prediction
    
    for _ in range(5):  # Small number of epochs
        optimizer.zero_grad()
        outputs = self(correction_data['images'])
        loss = criterion(outputs[0], correction_data['risks'])
        loss.backward()
        optimizer.step()
    
    torch.save(self.state_dict(), 'model_weights.pth')