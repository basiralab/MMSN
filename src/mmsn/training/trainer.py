import torch.nn.functional as F
def train_sheaf(model, train_loader, optimizer, criterion=None, num_classes=None,
          alpha=0.1,

          return_feats=False,
          use_histology=True):
    #torch.autograd.set_detect_anomaly(True)
    #print(f"Model parameters before: {list(model.parameters())[0][:5]}")
    model.train()
    total_loss = 0
    preds, trues = [], []
    all_mri_feats = []
    all_labels = []
    all_histo_feats = []
    all_latents = []



    for batch in train_loader:
        # 🔧 FIX: Unpack dictionary instead of tuple
        mri_data = batch['mri']
        histo_data = batch['histo']  # This is your histology data
        print(f"histo_data: {histo_data}")
        labels = batch['labels']

        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(mri_data, histo_data)

        logits = outputs['logits']
        sheaf_loss = outputs['sheaf_loss']


  

        clf_loss = F.binary_cross_entropy_with_logits(
            logits, labels
        )




        loss = clf_loss + alpha * sheaf_loss


        optimizer.zero_grad()
        loss.backward()




        optimizer.step()

        total_loss += loss.item()



        probs = torch.sigmoid(logits).detach().cpu().numpy()

        # Apply thresholding + fix all-zero predictions
        predicted = threshold_and_fix(probs, threshold=0.5)

        # Logging
        print(f"predicted: {predicted}")
        print(f"predicted type: {type(predicted)}")
        print(f"predicted shape: {predicted.shape}")
        predicted_tensor = torch.tensor(predicted)  # Convert numpy array back to torch.Tensor
        preds.append(predicted_tensor)
        trues.append(labels)



    f1_macro_score = f1_macro(torch.cat(preds).numpy(), torch.cat(trues).numpy())
    acc = accuracy(torch.cat(trues).numpy(), torch.cat(preds).numpy())
    sens = sensitivity(torch.cat(preds), torch.cat(trues), num_classes)
    spec = specificity(torch.cat(preds), torch.cat(trues), num_classes)
    f1_micro_score = f1_micro(torch.cat(preds).numpy(), torch.cat(trues).numpy())

    avg_loss = total_loss / len(train_loader)


    return avg_loss, acc, sens, spec, f1_macro_score, f1_micro_score

def threshold_and_fix(preds, threshold=0.5):
    binary = (preds > threshold).astype(int)
    for i in range(binary.shape[0]):
        if binary[i].sum() == 0:
            binary[i][np.argmax(preds[i])] = 1  # Assign highest-score class
    return binary


import numpy as np
import torch

# Define a threshold for converting logits to binary predictions
PREDICTION_THRESHOLD = 0.5 # For BCEWithLogitsLoss outputs (logits)
from sklearn.metrics import f1_score

from sklearn.metrics import f1_score
import numpy as np

def f1_micro(predictions, labels, threshold=0.5):
    preds_binary = (predictions > threshold).astype(int)
    labels = labels.astype(int)
    return f1_score(labels, preds_binary, average='micro')


def f1_macro(predictions, labels, threshold=PREDICTION_THRESHOLD):
    # Convert logits to binary predictions
    preds_binary = (predictions > threshold).astype(int)
    labels = labels.astype(int)
    return f1_score(labels, preds_binary, average='macro')

def accuracy(predictions, labels):

    # Ensure both are numpy arrays and binary
    predictions = (predictions > PREDICTION_THRESHOLD).astype(int)
    labels = labels.astype(int)

    if predictions.shape != labels.shape:
         raise ValueError(f"Predictions shape {predictions.shape} does not match labels shape {labels.shape}")

    # Calculate the proportion of correctly predicted label entries (cell-wise accuracy)
    correct_predictions = (predictions == labels).sum()
    total_predictions = labels.size # Total number of individual label entries
    return correct_predictions / total_predictions

def sensitivity(predictions, labels, num_classes, threshold=PREDICTION_THRESHOLD):
    """
    Calculates sensitivity (True Positive Rate) for multi-label classification.
    Averages sensitivity across classes.
    predictions and labels are tensors.
    """
    preds_binary = (predictions > threshold).float()
    labels = labels.float()

    true_positives = torch.sum(preds_binary * labels, dim=0)
    actual_positives = torch.sum(labels, dim=0)

    # Avoid division by zero
    sensitivity_per_class = true_positives / (actual_positives + 1e-8)

    # Average sensitivity across classes, handling cases where a class has no actual positives
    return torch.mean(sensitivity_per_class[actual_positives > 0]).item() if torch.sum(actual_positives > 0) > 0 else 0.0


def specificity(predictions, labels, num_classes, threshold=PREDICTION_THRESHOLD):
    """
    Calculates specificity (True Negative Rate) for multi-label classification.
    Averages specificity across classes.
    predictions and labels are tensors.
    """
    preds_binary = (predictions > threshold).float()
    labels = labels.float()

    true_negatives = torch.sum((1 - preds_binary) * (1 - labels), dim=0)
    actual_negatives = torch.sum(1 - labels, dim=0)

    # Avoid division by zero
    specificity_per_class = true_negatives / (actual_negatives + 1e-8)

    # Average specificity across classes, handling cases where a class has no actual negatives
    return torch.mean(specificity_per_class[actual_negatives > 0]).item() if torch.sum(actual_negatives > 0) > 0 else 0.0