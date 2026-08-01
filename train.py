
# train.py
"""
Production-quality training script for Goggles Detection
Features:
- EfficientNet-B0 from model.py
- AMP
- AdamW
- CosineAnnealingLR
- Early stopping
- Resume support
- Automatic class weights
- Best model saving
- Test evaluation
- Confusion matrix
- Classification report
- History CSV
"""

import os
import csv
import random
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import create_model

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent   # Go up one folder

DATASET_DIR = BASE_DIR / "custom" / "cropped_dataset"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

WEIGHTS_DIR = "weights"
PLOTS_DIR = "plots"
LOGS_DIR = "logs"

BEST_MODEL = os.path.join(WEIGHTS_DIR, "best_model.pth")
LAST_CHECKPOINT = os.path.join(WEIGHTS_DIR, "last_checkpoint.pth")

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_transforms():
    mean=[0.485,0.456,0.406]
    std=[0.229,0.224,0.225]
    train_tf=transforms.Compose([
        transforms.Resize((240,240)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean,std)
    ])
    test_tf=transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean,std)
    ])
    return train_tf,test_tf

def get_dataloaders():
    train_tf,test_tf=get_transforms()
    train_ds=datasets.ImageFolder(TRAIN_DIR,train_tf)
    val_ds=datasets.ImageFolder(VAL_DIR,test_tf)
    test_ds=datasets.ImageFolder(TEST_DIR,test_tf)

    loader_args=dict(batch_size=BATCH_SIZE,num_workers=2,pin_memory=True)
    train_loader=DataLoader(train_ds,shuffle=True,**loader_args)
    val_loader=DataLoader(val_ds,shuffle=False,**loader_args)
    test_loader=DataLoader(test_ds,shuffle=False,**loader_args)

    labels=np.array(train_ds.targets)
    weights=compute_class_weight(class_weight="balanced",classes=np.unique(labels),y=labels)
    weights=torch.tensor(weights,dtype=torch.float32).to(DEVICE)
    return train_loader,val_loader,test_loader,train_ds.classes,weights

def train_one_epoch(model,loader,criterion,optimizer,scaler):
    model.train()
    loss_sum=correct=total=0
    for x,y in loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
            out=model(x)
            loss=criterion(out,y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum+=loss.item()*x.size(0)
        pred=out.argmax(1)
        correct+=(pred==y).sum().item()
        total+=y.size(0)
    return loss_sum/total,100*correct/total

@torch.no_grad()
def validate(model,loader,criterion):
    model.eval()
    loss_sum=correct=total=0
    for x,y in loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
            out=model(x)
            loss=criterion(out,y)
        loss_sum+=loss.item()*x.size(0)
        pred=out.argmax(1)
        correct+=(pred==y).sum().item()
        total+=y.size(0)
    return loss_sum/total,100*correct/total

def save_checkpoint(state,path):
    torch.save(state,path)

def load_checkpoint(path,model,optimizer=None,scheduler=None):
    if not os.path.exists(path):
        return 0,0.0
    ck=torch.load(path,map_location=DEVICE)
    model.load_state_dict(ck["model"])
    if optimizer: optimizer.load_state_dict(ck["optimizer"])
    if scheduler: scheduler.load_state_dict(ck["scheduler"])
    return ck["epoch"]+1,ck["best_acc"]

@torch.no_grad()
def test_model(model,loader,classes):
    model.eval()
    yt,yp=[],[]
    for x,y in loader:
        x=x.to(DEVICE)
        p=model(x).argmax(1).cpu().numpy()
        yp.extend(p)
        yt.extend(y.numpy())
    acc=100*np.mean(np.array(yt)==np.array(yp))
    print(f"\nTest Accuracy: {acc:.2f}%")
    print("\nClassification Report")
    print(classification_report(yt,yp,target_names=classes))
    print("Confusion Matrix")
    print(confusion_matrix(yt,yp))

def plot_history(hist):
    epochs=range(1,len(hist["train_loss"])+1)
    plt.figure()
    plt.plot(epochs,hist["train_loss"],label="Train")
    plt.plot(epochs,hist["val_loss"],label="Val")
    plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.savefig(os.path.join(PLOTS_DIR,"loss.png"),dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs,hist["train_acc"],label="Train")
    plt.plot(epochs,hist["val_acc"],label="Val")
    plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.savefig(os.path.join(PLOTS_DIR,"accuracy.png"),dpi=200)
    plt.close()

def main():
    set_seed()
    for d in [WEIGHTS_DIR,PLOTS_DIR,LOGS_DIR]:
        os.makedirs(d,exist_ok=True)

    train_loader,val_loader,test_loader,classes,class_weights=get_dataloaders()

    model=create_model().to(DEVICE)
    criterion=nn.CrossEntropyLoss(weight=class_weights)
    optimizer=AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler=CosineAnnealingLR(optimizer,T_max=EPOCHS)
    scaler=torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    start_epoch,best_acc=load_checkpoint(LAST_CHECKPOINT,model,optimizer,scheduler)
    patience=7
    wait=0
    hist={k:[] for k in ["train_loss","val_loss","train_acc","val_acc"]}

    csv_path=os.path.join(LOGS_DIR,"history.csv")
    if start_epoch==0:
        with open(csv_path,"w",newline="") as f:
            csv.writer(f).writerow(["epoch","train_loss","train_acc","val_loss","val_acc","lr"])

    for epoch in range(start_epoch,EPOCHS):
        tr_loss,tr_acc=train_one_epoch(model,train_loader,criterion,optimizer,scaler)
        va_loss,va_acc=validate(model,val_loader,criterion)
        lr=optimizer.param_groups[0]["lr"]
        scheduler.step()

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {tr_loss:.4f}")
        print(f"Train Accuracy: {tr_acc:.2f}%")
        print(f"Validation Loss: {va_loss:.4f}")
        print(f"Validation Accuracy: {va_acc:.2f}%")
        print(f"Learning Rate: {lr:.6f}")

        for k,v in zip(hist.keys(),[tr_loss,va_loss,tr_acc,va_acc]):
            hist[k].append(v)

        with open(csv_path,"a",newline="") as f:
            csv.writer(f).writerow([epoch+1,tr_loss,tr_acc,va_loss,va_acc,lr])

        save_checkpoint({"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"best_acc":best_acc},LAST_CHECKPOINT)

        if va_acc>best_acc:
            best_acc=va_acc
            wait=0
            torch.save(model.state_dict(),BEST_MODEL)
        else:
            wait+=1
            if wait>=patience:
                print("Early stopping triggered.")
                break

    plot_history(hist)
    model.load_state_dict(torch.load(BEST_MODEL,map_location=DEVICE))
    test_model(model,test_loader,classes)

if __name__=="__main__":
    main()
