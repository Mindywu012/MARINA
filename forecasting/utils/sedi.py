import numpy as np

def is_heatwave(anomalies, min_duration=5):
    """
    Check if there is a heatwave in the given anomalies.
    Parameters:
    anomalies (numpy array): Array of anomalies (True if anomalous, False otherwise).
    min_duration (int): Minimum duration in days to qualify as a heatwave.
    Returns:
    bool: True if there is a heatwave, False otherwise.
    """
    count = 0
    for anomaly in anomalies.flatten():
        if anomaly:
            count += 1
            if count >= min_duration:
                return True
        else:
            count = 0
    return False

def calculate_sedi(H, F):
    """
    Calculate the Symmetric Extremal Dependence Index (SEDI).
    Parameters:
    H (float): Hit rate (ratio of true positives to total observed events).
    F (float): False alarm rate (ratio of false positives to total observed non-events).
    Returns:
    float: The SEDI value.
    """
    H = max(min(H, 0.999), 0.001)
    F = max(min(F, 0.999), 0.001)
    if H == 0 or H == 1 or F == 0 or F == 1:
        return np.nan  # SEDI is undefined for these values
    numerator = np.log(F) - np.log(H) - np.log(1 - F) + np.log(1 - H)
    denominator = np.log(F) + np.log(H) + np.log(1 - F) + np.log(1 - H)
    sedi = numerator / denominator
    return sedi

def sedi_metrics(predictions_list, ground_truths_list, min_duration=5):
    """
    Calculate hit rate (H) and false alarm rate (F) for the given predictions and ground truths.
    Parameters:
    predictions_list (list): List of numpy arrays containing model predictions (True if heatwave, False otherwise).
    ground_truths_list (list): List of numpy arrays containing ground truth values (True if heatwave, False otherwise).
    min_duration (int): Minimum duration in days to qualify as a heatwave.
    Returns:
    float: Hit rate (H)
    float: False alarm rate (F)
    """
    all_model_heatwaves = []
    all_ground_truth_heatwaves = []
    for predictions, ground_truths in zip(predictions_list, ground_truths_list):
        bs = predictions.shape[0]
        model_heatwaves = [is_heatwave(predictions[i], min_duration) for i in range(bs)]
        ground_truth_heatwaves = [is_heatwave(ground_truths[i], min_duration) for i in range(bs)]
        all_model_heatwaves.extend(model_heatwaves)
        all_ground_truth_heatwaves.extend(ground_truth_heatwaves)
    TP = sum([pred and gt for pred, gt in zip(all_model_heatwaves, all_ground_truth_heatwaves)])
    FP = sum([pred and not gt for pred, gt in zip(all_model_heatwaves, all_ground_truth_heatwaves)])
    TN = sum([not pred and not gt for pred, gt in zip(all_model_heatwaves, all_ground_truth_heatwaves)])
    FN = sum([not pred and gt for pred, gt in zip(all_model_heatwaves, all_ground_truth_heatwaves)])
    H = TP / (TP + FN) if (TP + FN) > 0 else 0
    F = FP / (FP + TN) if (FP + TN) > 0 else 0
    sedi = calculate_sedi(H, F)
    return sedi, H, F
if __name__ == "__main__":
    # Example data
    input_anomalies = [
        [True, True, True, True, False, False, False],
        [False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False],
        [False, False, False, True, True, True, True],
        # Add more input anomalies as needed
    ]
    model_outputs = [
        [True, True, True, True, True, True, True, True],
        [False, False, True, True, True, True, True],
        [True, True, True, True, False, False, False],
        [False, False, False, False, False, False, False],
        [False, False, False, True, True, True, True],
        # Add more weekly predictions as needed
    ]
    ground_truths = [
        [True, True, True, True, True, False, False],
        [False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False],
        [True, False, False, True, True, True, True],
        # Add more weekly ground truth as needed
    ]
    # Calculate hit rate and false alarm rate
    sedi_value = calculate_metrics(model_outputs, ground_truths, input_anomalies)
    print(f"SEDI: {sedi_value:.4f}")
