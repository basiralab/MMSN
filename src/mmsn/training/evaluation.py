import torch
import torch.nn.functional as F
def evaluate_sheaf(model, test_loader,num_classes=None, criterion=None, alpha=0.1, return_feats=True):
    print("Evaluation has started!")
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_outputs = []
    all_latents = []

    with torch.no_grad():
        for batch in test_loader:
            mri_data = batch['mri']
            histo_data = batch['histo']  # This is your histology data
            labels = batch['labels']


            outputs = model(mri_data, histo_data)
            #total_loss, loss_dict, results = model.compute_loss(mri_data, histo_data)
            #vae_loss = total_loss
            logits = outputs['logits']

            clf_loss = F.binary_cross_entropy_with_logits(logits, labels)
            sheaf_loss = outputs['sheaf_loss']


            loss = clf_loss + alpha * sheaf_loss
            total_loss += loss.item()
            probs = torch.sigmoid(logits).detach().cpu().numpy()

            # Apply thresholding + fix all-zero predictions
            predicted = threshold_and_fix(probs, threshold=0.5)

            # Logging
            print(f"predicted: {predicted}")
            print(f"predicted type: {type(predicted)}")
            print(f"predicted shape: {predicted.shape}")
            predicted_tensor = torch.tensor(predicted)  # Convert numpy array back to torch.Tensor




            all_preds.append(predicted_tensor)
            print(f"all_preds shape: {all_preds[0].shape}")

            all_labels.append(labels)
            print(f"all_labels shape: {all_labels[0].shape}")

            all_outputs.append(logits)
            print(f"all_outputs shape: {all_outputs[0].shape}")




        avg_loss = total_loss / len(test_loader)
        print(f"all_preds types: {[type(p) for p in all_preds[:3]]}")  # Check first 3
        print(f"all_labels types: {[type(l) for l in all_labels[:3]]}")
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        f1_macro_score = f1_macro(all_preds.numpy(), all_labels.numpy())
        acc = accuracy(all_labels.numpy(), all_preds.numpy())
        sens = sensitivity(all_preds, all_labels, num_classes)
        spec = specificity(all_preds, all_labels, num_classes)
        f1_micro_score = f1_micro(all_preds.numpy(), all_labels.numpy())

    if return_feats:
        return avg_loss, acc, sens, spec, f1_macro_score, f1_micro_score, all_labels, all_preds, all_outputs
    else:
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