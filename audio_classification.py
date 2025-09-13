import os
import pandas as pd
import torchaudio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit

# --- 1. Dataset Class and Preparation ---
class UrbanSoundDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, transform=None, 
                 target_sample_rate=44100, target_sample_duration_s=1.0):
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.transform = transform
        self.target_sample_rate = target_sample_rate
        self.target_sample_duration = target_sample_duration_s
        self.target_sample_len = int(self.target_sample_duration*self.target_sample_rate)
        self.le = LabelEncoder()
        self.annotations['encoded_class'] = self.le.fit_transform(self.annotations['class'])

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        audio_path = os.path.join(self.audio_dir, 'audio', 'fold' + str(self.annotations.iloc[index, 5]), self.annotations.iloc[index, 0])
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample the audio if the sample rate is different
        if sr != self.target_sample_rate:
            waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sample_rate)(waveform)

        # Pad data by input channel and recording length
        waveform = F.pad(waveform, (0, self.target_sample_len - waveform.size(1), 0, 2-waveform.size(0))) 

        label = self.annotations.iloc[index, 8]  # Use 'encoded_class'
        
        if self.transform:
            specgram = self.transform(waveform)
        
        return specgram, label

# --- 2. Model Definition ---
class CNN(nn.Module):
    def __init__(self, n_fft, n_mels, num_classes=10):
        super(CNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(n_fft//2 * num_classes, n_mels),  # Adjust input size based on spectrogram dimensions; TODO: something doesn't quite work here for longer sample durations
            nn.ReLU(),
            nn.Linear(n_mels, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten the output for the fully connected layers
        x = self.fc_layers(x)
        return x

# --- 3. Training and Evaluation Functions ---
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(dataloader)

def evaluate_model(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

# --- 4. Main Script ---
if __name__ == "__main__":
    # Specify the dataset path and annotations file
    # data_dir = "./UrbanSound8K"
    data_dir = os.path.abspath(os.curdir)
    annotations_file = os.path.join(data_dir, "metadata", "UrbanSound8K.csv")

    # Download the dataset if it doesn't exist
    if not os.path.exists(data_dir):
        print("Downloading UrbanSound8K dataset...")
        # You will need to manually download and extract the dataset from:
        # https://urbansounddataset.weebly.com/urbansound8k.html
        # Place the extracted folder in the same directory as this script.
        # This example assumes the data is in ./UrbanSound8K
        exit("Please download and extract the UrbanSound8K dataset.")

    # Device configuration
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 10

    n_mels = 128
    n_fft = 2048
    hop_length = 512
    sample_rate = 44100
    sample_duration = 1.0 #s

    # Audio preprocessing transform: Mel-Spectrogram
    mel_spectrogram = nn.Sequential(
        MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels),
        AmplitudeToDB()
    )

    # Load dataset
    dataset = UrbanSoundDataset(annotations_file, data_dir, 
                                transform=mel_spectrogram, 
                                target_sample_rate=sample_rate,
                                target_sample_duration_s=sample_duration)
    
    # Split dataset into training and validation sets
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, )

    # Initialize model, loss function, and optimizer
    num_classes = len(dataset.le.classes_)
    model = CNN(n_fft, n_mels, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_dataloader, criterion, optimizer, device)
        val_accuracy = evaluate_model(model, val_dataloader, device)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Accuracy: {val_accuracy:.2f}%")

    print("Training finished.")
