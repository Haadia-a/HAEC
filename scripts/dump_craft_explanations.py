# import torch
# from torchvision import transforms
# from torch.utils.data import DataLoader
# import torch.nn.functional as F

# from sklearn.decomposition import NMF
# from sklearn.linear_model import Ridge
# from haecxai.modelhelpers.helper import VGG16_BinaryClassifier, MixedRailwayDataset

# import numpy as np
# import matplotlib.pyplot as plt
# from PIL import Image
# from tqdm import tqdm
# import pickle
# import json
# import warnings
# import joblib
# import shutil
# import random


# warnings.filterwarnings("ignore")  # Ignore warnings

# def sobol_rvs_owen(n, d, seed=None):
#         """
#         Fallback for sobol_rvs_owen: returns uniform [0, 1] samples.
#         """
#         rng = np.random.default_rng(seed)
#         return rng.uniform(0, 1, size=(n, d))

# class CRAFT:
#     """
#     Concept Recursive Activation FacTorization (CRAFT) implementation for VGG16
#     """
#     def __init__(self, model, target_layer="vgg.features.28", num_concepts=15, verbose=False):
#         """
#         Initialize CRAFT.

#         Args:
#             model: PyTorch model (VGG16)
#             target_layer: Layer to extract activations from
#             num_concepts: Number of concepts to extract
#             verbose: Whether to print detailed debug information
#         """
#         self.model = model
#         self.device = next(model.parameters()).device
#         self.target_layer = target_layer
#         self.num_concepts = num_concepts
#         self.concepts = None
#         self.nmf_model = None
#         self.sobol_importance = None
#         self.verbose = verbose

#         # Register hooks for activation extraction
#         self.activations = {}
#         self.register_hooks()

#     def register_hooks(self):
#         """Register forward hooks to extract activations from target layer"""
#         def get_activation(name):
#             def hook(model, input, output):
#                 self.activations[name] = output
#             return hook

#         # Parse the target layer path and get reference to the layer
#         layer_path = self.target_layer.split('.')
#         layer = self.model
#         for component in layer_path:
#             if component.isdigit():
#                 layer = layer[int(component)]
#             else:
#                 layer = getattr(layer, component)

#         # Register the hook
#         layer.register_forward_hook(get_activation(self.target_layer))

#     def extract_activations(self, dataloader):
#         """Extract activations from target layer for a dataloader"""
#         all_activations = []
#         all_labels = []

#         self.model.eval()
#         with torch.no_grad():
#             for inputs, labels in tqdm(dataloader, desc="Extracting activations"):
#                 inputs = inputs.to(self.device)
#                 _ = self.model(inputs)  # Forward pass to trigger hooks

#                 # Get activations from the target layer
#                 activation = self.activations[self.target_layer]

#                 # Reshape activations to (batch_size, channels, -1)
#                 batch_size, channels, h, w = activation.shape
#                 reshaped_activations = activation.view(batch_size, channels, -1)

#                 # Average spatial dimensions to get channel-wise activations
#                 channel_activations = reshaped_activations.mean(dim=2)

#                 # Collect activations and labels
#                 all_activations.append(channel_activations.cpu().numpy())
#                 all_labels.append(labels.cpu().numpy())

#         return np.vstack(all_activations), np.concatenate(all_labels)

#     def fit_concepts(self, activations):
#         """Fit NMF model to extract concepts from activations"""
#         # Ensure activations are non-negative (NMF requirement)
#         activations_nonneg = np.maximum(activations, 0)

#         # Apply Non-negative Matrix Factorization
#         self.nmf_model = NMF(n_components=self.num_concepts,
#                              init='random', random_state=42,
#                              max_iter=500, tol=1e-4)

#         # Fit NMF to get concepts (W) and coefficients (H)
#         self.nmf_model.fit(activations_nonneg)
#         self.concepts = self.nmf_model.components_  # Concept vectors (n_concepts, n_channels)

#         return self.concepts

#     def transform_activations(self, activations):
#         """Transform activations to concept space using the fitted NMF model"""
#         if self.nmf_model is None:
#             raise ValueError("NMF model not fitted. Call fit_concepts first.")

#         # Ensure activations are non-negative
#         activations_nonneg = np.maximum(activations, 0)

#         # Transform to get concept coefficients
#         concept_coefficients = self.nmf_model.transform(activations_nonneg)

#         return concept_coefficients

#     def compute_sobol_importance(self, concept_coefficients, labels, n_samples=10000):
#         """Compute Sobol indices for concept importance estimation"""
#         n_concepts = concept_coefficients.shape[1]

#         # Generate Sobol sequence samples
#         samples = sobol_rvs_owen(n_concepts, n_samples)

#         # Normalize to [0, 1] range
#         X_min = np.min(concept_coefficients, axis=0)
#         X_max = np.max(concept_coefficients, axis=0)
#         X_range = X_max - X_min

#         # Avoid division by zero
#         X_range[X_range == 0] = 1

#         # Scale Sobol samples to the range of concept coefficients
#         scaled_samples = X_min + samples.T * X_range

#         # Simple linear model to approximate the function (concept coefficients -> labels)

#         model = Ridge(alpha=1.0)
#         model.fit(concept_coefficients, labels)

#         # Predict using the Sobol samples
#         y_pred = model.predict(scaled_samples)

#         # Compute first-order Sobol indices
#         sobol_indices = np.zeros(n_concepts)
#         y_var = np.var(y_pred)

#         if y_var > 0:
#             for i in range(n_concepts):
#                 # Sort samples by the i-th dimension
#                 sorted_idx = np.argsort(samples[:, i])
#                 sorted_y = y_pred[sorted_idx]

#                 # Compute conditional variance
#                 window_size = 100  # Moving window size
#                 cond_means = np.zeros(n_samples - window_size)

#                 for j in range(n_samples - window_size):
#                     cond_means[j] = np.mean(sorted_y[j:j+window_size])

#                 # First-order Sobol index is Var(E[Y|Xi]) / Var(Y)
#                 cond_var = np.var(cond_means)
#                 sobol_indices[i] = cond_var / y_var

#         self.sobol_importance = sobol_indices

#         # Normalize to sum to 1
#         if np.sum(sobol_indices) > 0:
#             self.sobol_importance = sobol_indices / np.sum(sobol_indices)

#         return self.sobol_importance

#     def compute_concept_attributions(self, input_image):
#         """
#         Compute concept attribution maps for a given input image using Grad-CAM approach

#         Args:
#             input_image: PyTorch tensor of shape (1, 3, 512, 512)

#         Returns:
#             dict: Mapping of concept_id to attribution map
#         """
#         if self.concepts is None:
#             raise ValueError("Concepts not fitted. Call fit_concepts first.")

#         self.model.eval()

#         # Prepare input
#         input_image = input_image.to(self.device)
#         input_image.requires_grad_(True)

#         # Forward pass
#         output = self.model(input_image)

#         # Get activation from target layer without detaching to preserve computation graph
#         activation = self.activations[self.target_layer]

#         # Set requires_grad and retain_grad on activation
#         activation.retain_grad()

#         # Compute concept coefficients for this activation (doesn't need gradients)
#         batch_size, channels, h, w = activation.shape
#         reshaped_activation = activation.view(batch_size, channels, -1).mean(dim=2).detach().cpu().numpy()
#         concept_coefficients = self.transform_activations(reshaped_activation)

#         # Initialize dict to store concept maps
#         concept_maps = {}
#         valid_map_count = 0
#         total_concepts = self.num_concepts

#         # Process each concept
#         for concept_idx in range(self.num_concepts):
#             try:
#                 # Zero gradients for this iteration
#                 self.model.zero_grad()
#                 if activation.grad is not None:
#                     activation.grad.zero_()

#                 # Get concept weights for activation channels
#                 concept_weights = torch.tensor(self.concepts[concept_idx],
#                                              device=self.device, dtype=torch.float32)

#                 # Compute weighted activation sum using proper shape
#                 concept_weights_expanded = concept_weights.view(1, -1, 1, 1)
#                 weighted_activation = (activation * concept_weights_expanded).sum()

#                 # Backprop to get gradients w.r.t activation (not input)
#                 weighted_activation.backward(retain_graph=True)

#                 # Check if we got valid gradients for the activation
#                 if activation.grad is None:
#                     if self.verbose:
#                         print(f"ERROR in concept {concept_idx}: No gradients computed for activation")
#                     uniform_heatmap = np.ones((input_image.shape[2], input_image.shape[3])) * 0.5
#                     concept_maps[concept_idx] = uniform_heatmap
#                     continue

#                 # Get gradient with respect to activation
#                 gradients = activation.grad.clone()

#                 # Check for valid gradients
#                 if not torch.isfinite(gradients).all():
#                     if self.verbose:
#                         print(f"ERROR in concept {concept_idx}: Non-finite gradients")
#                     uniform_heatmap = np.ones((input_image.shape[2], input_image.shape[3])) * 0.5
#                     concept_maps[concept_idx] = uniform_heatmap
#                     continue

#                 # Compute alpha weights from activation gradients (global average pooling)
#                 alpha = torch.mean(gradients, dim=(2, 3), keepdim=True)

#                 # Compute weighted sum of activation maps
#                 # alpha: [1, 512, 1, 1], activation: [1, 512, H, W]
#                 cam = torch.sum(alpha * activation, dim=1, keepdim=True)

#                 # Apply ReLU to focus on features that positively influence the concept
#                 cam = torch.relu(cam)

#                 # Resize CAM to input size using bilinear interpolation
#                 cam_resized = F.interpolate(cam, size=(input_image.shape[2], input_image.shape[3]),
#                                           mode='bilinear', align_corners=False)

#                 # Safe normalization with checks
#                 cam_min = cam_resized.min()
#                 cam_max = cam_resized.max()

#                 # Check if we can properly normalize
#                 if torch.isfinite(cam_min) and torch.isfinite(cam_max) and (cam_max - cam_min) > 1e-6:
#                     # Normalize to [0,1]
#                     cam_norm = (cam_resized - cam_min) / (cam_max - cam_min + 1e-8)
#                     cam_norm = torch.clamp(cam_norm, 0, 1)
#                     concept_maps[concept_idx] = cam_norm.squeeze().cpu().detach().numpy()
#                     valid_map_count += 1
#                 else:
#                     if self.verbose:
#                         print(f"WARNING in concept {concept_idx}: Cannot normalize heatmap, using uniform fallback")
#                     uniform_heatmap = np.ones((input_image.shape[2], input_image.shape[3])) * 0.5
#                     concept_maps[concept_idx] = uniform_heatmap

#             except Exception as e:
#                 if self.verbose:
#                     print(f"ERROR in concept {concept_idx}: {str(e)}")
#                 # Fallback to uniform heatmap
#                 uniform_heatmap = np.ones((input_image.shape[2], input_image.shape[3])) * 0.5
#                 concept_maps[concept_idx] = uniform_heatmap

#         if self.verbose:
#             print(f"Generated {valid_map_count}/{total_concepts} valid concept maps")

#         # Final validation check - ensure no NaNs in any map
#         for concept_idx, heatmap in concept_maps.items():
#             if not np.isfinite(heatmap).all():
#                 if self.verbose:
#                     print(f"WARNING: Replacing non-finite values in concept {concept_idx}")
#                 concept_maps[concept_idx] = np.ones_like(heatmap) * 0.5

#         return concept_maps

#     def save_results(self, output_dir, concept_maps, input_filename=None, importance=None):
#         """
#         Save concept results to disk in the format needed for metrics evaluation

#         Args:
#             output_dir: Directory to save results
#             concept_maps: Dictionary of concept attribution maps
#             input_filename: Name of the input file (used for naming)
#             importance: Optional importance scores for concepts
#         """
#         os.makedirs(output_dir, exist_ok=True)

#         # Create heatmaps directory
#         heatmaps_dir = os.path.join(output_dir, "heatmaps")
#         os.makedirs(heatmaps_dir, exist_ok=True)

#         # Create images directory if not already created
#         images_dir = os.path.join(output_dir, "images")
#         os.makedirs(images_dir, exist_ok=True)

#         # Save concept vectors
#         np.save(os.path.join(output_dir, "concepts.npy"), self.concepts)

#         # Save concept maps
#         for concept_id, heatmap in concept_maps.items():
#             if input_filename:
#                 # Remove extension from filename
#                 base_name = os.path.splitext(input_filename)[0]
#                 np.save(os.path.join(heatmaps_dir, f"{base_name}_{concept_id}.npy"), heatmap)

#                 # Create and save a visualization of the heatmap (only when verbose)
#                 if self.verbose:
#                     plt.figure(figsize=(5, 5))
#                     plt.imshow(heatmap, cmap='viridis')
#                     plt.axis('off')
#                     plt.colorbar()
#                     plt.savefig(os.path.join(heatmaps_dir, f"{base_name}_{concept_id}.png"))
#                     plt.close()
#             else:
#                 np.save(os.path.join(heatmaps_dir, f"concept_{concept_id}.npy"), heatmap)

#                 # Create and save a visualization of the heatmap (only when verbose)
#                 if self.verbose:
#                     plt.figure(figsize=(5, 5))
#                     plt.imshow(heatmap, cmap='viridis')
#                     plt.axis('off')
#                     plt.colorbar()
#                     plt.savefig(os.path.join(heatmaps_dir, f"concept_{concept_id}.png"))
#                     plt.close()

#         # Save importance scores
#         if importance is not None or self.sobol_importance is not None:
#             importance_scores = importance if importance is not None else self.sobol_importance
#             with open(os.path.join(output_dir, "importance.json"), 'w') as f:
#                 json.dump({str(i): float(score) for i, score in enumerate(importance_scores)}, f, indent=2)


# def run_craft(model_path,
#               train_img_dir,
#               train_annot_dir,
#               test_img_dir,
#               test_annot_dir,
#               output_dir="craft",
#               batch_size=8,
#               num_concepts=15,
#               target_layer="vgg.features.28",
#               verbose=False):
#     """
#     Run the CRAFT pipeline on a dataset

#     Args:
#         model_path: Path to the trained model
#         train_img_dir: Directory with training images
#         train_annot_dir: Directory with training annotations
#         test_img_dir: Directory with test images
#         test_annot_dir: Directory with test annotations
#         output_dir: Directory to save results (defaults to "craft")
#         batch_size: Batch size for data loading
#         num_concepts: Number of concepts to extract
#         target_layer: Layer to extract activations from
#         verbose: Whether to print detailed debug information

#     Returns:
#         CRAFT: The fitted CRAFT model instance
#     """
#     # Load model
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model = VGG16_BinaryClassifier(pretrained=False)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.to(device)
#     model.eval()

#     # Define transforms
#     transform = transforms.Compose([
#         transforms.Resize((512, 512)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.4045, 0.4143, 0.4043], std=[0.2852, 0.2935, 0.2993])
#     ])

#     # Create datasets and dataloaders
#     train_dataset = MixedRailwayDataset(train_img_dir, train_annot_dir, transform=transform)
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

#     test_dataset = MixedRailwayDataset(test_img_dir, test_annot_dir, transform=transform)
#     test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

#     # Initialize CRAFT with verbose flag
#     craft = CRAFT(model, target_layer=target_layer, num_concepts=num_concepts, verbose=verbose)

#     # Extract activations from training set
#     print("Extracting activations from training set...")
#     train_activations, train_labels = craft.extract_activations(train_loader)

#     # Fit concepts using NMF
#     print("Fitting concepts using NMF...")
#     craft.fit_concepts(train_activations)

#     # Create the output directory structure
#     os.makedirs(output_dir, exist_ok=True)

#     # Save the NMF model for later use
#     joblib.dump(craft.nmf_model, os.path.join(output_dir, "nmf_model.pkl"))

#     # Compute concept coefficients for training set
#     concept_coefficients = craft.transform_activations(train_activations)

#     # Compute Sobol importance
#     print("Computing concept importance using Sobol indices...")
#     sobol_importance = craft.compute_sobol_importance(concept_coefficients, train_labels)

#     # Create heatmaps and images directories
#     heatmaps_dir = os.path.join(output_dir, "heatmaps")
#     images_dir = os.path.join(output_dir, "images")
#     os.makedirs(heatmaps_dir, exist_ok=True)
#     os.makedirs(images_dir, exist_ok=True)

#     # Process test set images
#     print("Generating concept attribution maps for test set...")
#     for i, (inputs, labels) in enumerate(tqdm(test_loader, desc="Processing test images")):
#         if i >= 10:  # Process only first 10 batches for demo
#             break

#         # Process each image in the batch
#         for j in range(inputs.size(0)):
#             input_image = inputs[j:j+1]

#             # Compute concept attribution maps
#             concept_maps = craft.compute_concept_attributions(input_image)

#             # Create a unique filename for this image
#             image_filename = f"test_image_{i*batch_size+j}.png"

#             # Save the original image for reference
#             img = transforms.ToPILImage()(inputs[j].cpu())
#             img.save(os.path.join(images_dir, image_filename))

#             # Save results
#             craft.save_results(output_dir, concept_maps, image_filename, sobol_importance)

#     print(f"CRAFT processing complete! Results saved to {output_dir}/")
#     return craft

# # This function will be used by metrics.py to generate explanations
# def craft_explainer_fn(model, inputs, verbose=False):
#     """
#     Function to generate CRAFT explanations compatible with metrics.py

#     Args:
#         model: Trained PyTorch model
#         inputs: Batch of input images
#         verbose: Whether to print detailed logging information

#     Returns:
#         torch.Tensor: Aggregated attribution maps
#     """
#     print("Running CRAFT explanation generation...")

#     # Load pre-computed concepts
#     craft_dir = "craft_results"
#     concepts_path = os.path.join(craft_dir, "concepts.npy")
#     importance_path = os.path.join(craft_dir, "importance.json")

#     if not os.path.exists(concepts_path) or not os.path.exists(importance_path):
#         raise FileNotFoundError(f"CRAFT results not found at {concepts_path}. Run run_craft() first.")

#     # Load concepts and importance scores
#     concepts = np.load(concepts_path)
#     with open(importance_path, 'r') as f:
#         importance_dict = json.load(f)
#         importance = np.array([importance_dict[str(i)] for i in range(len(importance_dict))])

#     # Normalize importance scores to sum to 1.0 for proper weighting
#     if np.sum(importance) > 0:
#         importance = importance / np.sum(importance)
#     else:
#         # If all importance scores are 0 or negative, use uniform weighting
#         importance = np.ones_like(importance) / len(importance)
#         print("WARNING: All importance scores are zero or negative. Using uniform weighting.")

#     # Initialize CRAFT with verbose flag
#     craft = CRAFT(model, target_layer="vgg.features.28", num_concepts=len(concepts), verbose=verbose)
#     craft.concepts = concepts
#     craft.sobol_importance = importance

#     # Load NMF model if it exists
#     nmf_path = os.path.join(craft_dir, "nmf_model.pkl")
#     if os.path.exists(nmf_path):
#         craft.nmf_model = joblib.load(nmf_path)
#         if verbose:
#             print(f"Loaded NMF model from {nmf_path}")
#     else:
#         raise FileNotFoundError(f"Missing {nmf_path}. Please run run_craft() first.")

#     # Process in batch mode to improve performance
#     device = inputs.device
#     batch_size = inputs.size(0)
#     original_shape = inputs.shape[2:]  # Original spatial dimensions
#     attributions = []
#     valid_counter = 0

#     if verbose:
#         print(f"Processing batch of {batch_size} images...")

#     # Process each input separately (needed because of gradient computation)
#     for i in range(batch_size):
#         input_image = inputs[i:i+1]
#         if verbose:
#             print(f"\nProcessing image {i+1}/{batch_size}...")

#         try:
#             # Compute concept attribution maps
#             concept_maps = craft.compute_concept_attributions(input_image)

#             # Count valid non-uniform maps
#             valid_maps = {k: v for k, v in concept_maps.items()
#                          if v is not None and np.isfinite(v).all() and not np.all(v == v.flatten()[0])}

#             if verbose:
#                 print(f"Image {i+1}: Found {len(valid_maps)}/{len(concept_maps)} valid concept maps")

#             if len(valid_maps) == 0:
#                 # If no valid maps, create a uniform heatmap
#                 print(f"WARNING: No valid attribution maps for image {i+1}. Using uniform heatmap.")
#                 uniform_map = np.ones(original_shape) * 0.5
#                 attributions.append(torch.tensor(uniform_map, dtype=torch.float32).unsqueeze(0))
#                 continue

#             # Use only valid concept maps for aggregation
#             # Aggregate attribution maps weighted by concept importance
#             aggregated_map = np.zeros(original_shape, dtype=np.float32)
#             total_weight = 0.0

#             for concept_id, heatmap in valid_maps.items():
#                 weight = importance[concept_id]
#                 if weight > 0:  # Only use positive importance concepts
#                     # Skip highly correlated maps check (only when verbose)
#                     if verbose and len(aggregated_map.nonzero()[0]) > 0:
#                         corr = np.corrcoef(heatmap.flatten(),
#                                          (aggregated_map/total_weight).flatten())[0, 1] if total_weight > 0 else 0
#                         if abs(corr) > 0.95 and len(valid_maps) > 3:
#                             print(f"  Skipping concept {concept_id} (correlation: {corr:.4f})")
#                             continue

#                     aggregated_map += weight * heatmap
#                     total_weight += weight

#             # If no concepts contributed with positive weight
#             if total_weight <= 0:
#                 print(f"WARNING: No concepts with positive importance for image {i+1}")
#                 aggregated_map = np.ones(original_shape) * 0.5
#             else:
#                 # Normalize by total weight used
#                 aggregated_map /= total_weight
#                 valid_counter += 1

#             # Final checks and normalization
#             if not np.isfinite(aggregated_map).all():
#                 print(f"WARNING: Non-finite values in aggregated map for image {i+1}")
#                 # Replace any NaN/Inf with 0.5
#                 aggregated_map = np.nan_to_num(aggregated_map, nan=0.5, posinf=1.0, neginf=0.0)

#             # Min-max normalization if there's a range to normalize
#             map_min, map_max = np.min(aggregated_map), np.max(aggregated_map)
#             if np.isclose(map_min, map_max):
#                 print(f"WARNING: Constant aggregated map for image {i+1}")
#                 aggregated_map = np.ones_like(aggregated_map) * 0.5
#             else:
#                 # Normal min-max normalization
#                 aggregated_map = (aggregated_map - map_min) / (map_max - map_min)

#             # Ensure values are in [0, 1]
#             aggregated_map = np.clip(aggregated_map, 0.0, 1.0)

#             # Convert to tensor and add to list
#             attributions.append(torch.tensor(aggregated_map, dtype=torch.float32).unsqueeze(0))

#         except Exception as e:
#             print(f"ERROR processing image {i+1}: {str(e)}")
#             # Fallback to a uniform heatmap
#             uniform_map = np.ones(original_shape) * 0.5
#             attributions.append(torch.tensor(uniform_map, dtype=torch.float32).unsqueeze(0))

#     # Stack all attributions into a batch tensor
#     stacked_attributions = torch.stack(attributions).to(device)

#     print(f"Generated valid attributions for {valid_counter}/{batch_size} images")

#     # Final validation check
#     if not torch.isfinite(stacked_attributions).all():
#         print("CRITICAL: Found non-finite values in final attributions after all checks!")
#         stacked_attributions = torch.nan_to_num(stacked_attributions, nan=0.5, posinf=1.0, neginf=0.0)
#         stacked_attributions = torch.clamp(stacked_attributions, 0.0, 1.0)

#     print("CRAFT explanation generation complete")
#     return stacked_attributions

# def prepare_inria_split(raw_img_dir, raw_label_dir,
#                         out_train_img, out_train_label,
#                         out_test_img, out_test_label,
#                         split_ratio=0.8, seed=42, num_train=10, num_test=10):

#     # Clean destination dirs
#     for d in [out_train_img, out_train_label, out_test_img, out_test_label]:
#         if os.path.exists(d):
#             shutil.rmtree(d)
#         os.makedirs(d, exist_ok=True)

#     # List and shuffle all available images
#     img_files = [f for f in os.listdir(raw_img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
#     img_files.sort()
#     random.seed(seed)
#     random.shuffle(img_files)

#     train_imgs = img_files[:num_train]
#     test_imgs = img_files[num_train:num_train+num_test]

#     for split, img_list, img_out, label_out in [
#         ("train", train_imgs, out_train_img, out_train_label),
#         ("test", test_imgs, out_test_img, out_test_label)
#     ]:
#         for img_name in img_list:
#             # Copy/symlink image
#             src_img = os.path.join(raw_img_dir, img_name)
#             dst_img = os.path.join(img_out, img_name)
#             try:
#                 os.symlink(os.path.abspath(src_img), dst_img)
#             except Exception:
#                 shutil.copy2(src_img, dst_img)

#             # Match label
#             base, _ = os.path.splitext(img_name)
#             for ext in [".json", ".txt"]:
#                 label_name = base + ext
#                 src_label = os.path.join(raw_label_dir, label_name)
#                 if os.path.exists(src_label):
#                     dst_label = os.path.join(label_out, label_name)
#                     try:
#                         os.symlink(os.path.abspath(src_label), dst_label)
#                     except Exception:
#                         shutil.copy2(src_label, dst_label)
#                     break

#     print(f"Train images: {len(train_imgs)}, Test images: {len(test_imgs)}")
#     return train_imgs, test_imgs

# if __name__ == "__main__":
#     # --- 1. DATA PREPARATION ---
#     raw_img_dir = os.path.join("data", "raw", "test", "imgs")
#     raw_label_dir = os.path.join("data", "raw", "test", "annots")
#     train_img_dir = os.path.join("data", "inria", "train", "imgs")
#     train_label_dir = os.path.join("data", "inria", "train", "annots")
#     test_img_dir = os.path.join("data", "inria", "test", "imgs")
#     test_label_dir = os.path.join("data", "inria", "test", "annots")
#     print("Preparing train/test split for INRIA dataset...")
#     train_imgs, test_imgs = prepare_inria_split(
#         raw_img_dir, raw_label_dir,
#         train_img_dir, train_label_dir,
#         test_img_dir, test_label_dir,
#         split_ratio=0.8, seed=42,
#         num_train=10, num_test=10
#     )

#     # --- 2. CRAFT SETUP ---
#     craft_dir = "craft_results"
#     concepts_path = os.path.join(craft_dir, "concepts.npy")
#     importance_path = os.path.join(craft_dir, "importance.json")
#     nmf_path = os.path.join(craft_dir, "nmf_model.pkl")
#     if not (os.path.exists(concepts_path) and os.path.exists(importance_path) and os.path.exists(nmf_path)):
#         print("CRAFT artifacts not found. Running run_craft()...")
#         model_path = os.path.join("models", "good_vgg16_512_inria_7_finetuned_epoch_3.pth")
#         run_craft(
#             model_path=model_path,
#             train_img_dir=train_img_dir,
#             train_annot_dir=train_label_dir,
#             test_img_dir=test_img_dir,
#             test_annot_dir=test_label_dir,
#             output_dir=craft_dir,
#             batch_size=8,
#             num_concepts=15,
#             target_layer="vgg.features.28",
#             verbose=True
#         )
#     else:
#         print("CRAFT artifacts found. Skipping run_craft().")

#     # --- 3. EXPLANATION GENERATION ---
#     print("Generating CRAFT explanations for test set...")
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model_path = os.path.join("models", "good_vgg16_512_inria_7_finetuned_epoch_3.pth")
#     model = VGG16_BinaryClassifier(pretrained=False)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.to(device)
#     model.eval()
#     transform = transforms.Compose([
#         transforms.Resize((512, 512)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.4045, 0.4143, 0.4043], std=[0.2852, 0.2935, 0.2993])
#     ])
#     test_dataset = MixedRailwayDataset(test_img_dir, test_label_dir, transform=transform)
#     test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
#     inputs_list = []
#     labels_list = []
#     for x, y in tqdm(test_loader, desc="Loading test set"):
#         inputs_list.append(x.squeeze(0))
#         labels_list.append(y.squeeze(0))
#     inputs_tensor = torch.stack(inputs_list)
#     labels_tensor = torch.stack(labels_list)
#     results_dir = "results"
#     os.makedirs(results_dir, exist_ok=True)
#     torch.save(inputs_tensor.cpu(), os.path.join(results_dir, "inputs_craft.pt"))
#     torch.save(labels_tensor.cpu(), os.path.join(results_dir, "labels_craft.pt"))
#     print(f"Saved inputs_craft.pt: {inputs_tensor.shape}")
#     print(f"Saved labels_craft.pt: {labels_tensor.shape}")
#     print("Generating CRAFT attribution maps...")
#     attributions = craft_explainer_fn(model, inputs_tensor.to(device), verbose=True)
#     torch.save(attributions.cpu(), os.path.join(results_dir, "heatmap_craft.pt"))
#     print(f"Saved heatmap_craft.pt: {attributions.shape}")
#     print("Summary:")
#     print(f"  inputs_craft.pt: {inputs_tensor.shape}")
#     print(f"  labels_craft.pt: {labels_tensor.shape}")
#     print(f"  heatmap_craft.pt: {attributions.shape}")


"""
Generate and save CRAFT explanations for a dataset split.

This script:
1. Loads a trained model.
2. Builds (or reuses) CRAFT concept artifacts.
3. Generates CRAFT explanations per batch.
4. Saves explanations and labels to disk for later evaluation.
"""

"""scripts/dump_craft_explanations.py

CLI utility to generate CRAFT explanations and store them to disk.

This version is written to be a role-model script:
- safe to import / safe to run `--help` without importing torch
- lazy imports for heavy dependencies
- small, well-named functions with a one-line description comment above each

IMPORTANT:
- Actual CRAFT generation depends on external packages/models.
  If those are not installed, the script will exit with a clear message.
"""
"""
scripts/dump_craft_explanations.py

Generate and save CRAFT explanations.

Design goals:
- Safe to import / safe to run `--help` even if torch is broken.
- Lazy imports for torch and any CRAFT deps.
- Clear, role-model structure with per-function purpose comments.

NOTE:
This script contains a minimal placeholder "CRAFT heatmap" generation
so you can smoke-test the pipeline. Replace generate_craft_heatmaps()
internals with your real CRAFT implementation.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple


# What it does: Import torch only when needed.
def ensure_torch():
    """Return torch or exit with a clear error message if torch fails to import."""
    try:
        import torch  # type: ignore
    except Exception as e:
        raise SystemExit(
            "PyTorch failed to import (DLL load error). This script delays torch imports, "
            "but you still need torch to generate CRAFT explanations.\n\n"
            f"Original error: {type(e).__name__}: {e}"
        )
    return torch


# What it does: Build CLI parser.
def build_parser() -> argparse.ArgumentParser:
    """Create argparse parser for dumping CRAFT explanations."""
    p = argparse.ArgumentParser(
        description="Generate and save CRAFT explanation heatmaps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", required=True, help="Where to write inputs.pt/labels.pt/heatmaps.pt")
    p.add_argument("--device", default="cuda", help="cuda or cpu (will fallback if cuda not available)")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size for placeholder generation")
    # Keep your project-specific args if needed:
    p.add_argument("--data-dir", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--layer-name", default="layer4")
    p.add_argument("--n-components", type=int, default=20)
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("-v", "--verbose", action="count", default=0)
    return p


# What it does: Save tensors and a manifest to disk.
def save_outputs(output_dir: Path, inputs: Any, labels: Any, heatmaps: Any) -> None:
    """Write inputs.pt, labels.pt, heatmaps.pt, and a manifest.json."""
    torch = ensure_torch()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(inputs.cpu(), output_dir / "inputs.pt")
    torch.save(labels.cpu(), output_dir / "labels.pt")
    torch.save(heatmaps.cpu(), output_dir / "heatmaps.pt")

    manifest: Dict[str, Any] = {
        "inputs_shape": list(getattr(inputs, "shape", ())),
        "labels_shape": list(getattr(labels, "shape", ())),
        "heatmaps_shape": list(getattr(heatmaps, "shape", ())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# What it does: Generate CRAFT heatmaps (placeholder default).
def generate_craft_heatmaps(args) -> Tuple[Any, Any, Any]:
    """Generate (inputs, labels, heatmaps). Replace with your real CRAFT pipeline."""
    torch = ensure_torch()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # Placeholder synthetic data so pipeline can be smoke-tested.
    inputs = torch.randn(args.batch_size, 3, 224, 224, device=device)
    labels = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    heatmaps = torch.rand(args.batch_size, 1, 224, 224, device=device)

    return inputs.detach().cpu(), labels.detach().cpu(), heatmaps.detach().cpu()


# What it does: Entrypoint.
def main(argv=None) -> None:
    """Parse args, generate heatmaps, and save results."""
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)

    inputs, labels, heatmaps = generate_craft_heatmaps(args)
    save_outputs(output_dir, inputs, labels, heatmaps)

    print("Saved CRAFT outputs to:", output_dir.resolve())


if __name__ == "__main__":
    main()
