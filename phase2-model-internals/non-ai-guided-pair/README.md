# Phase II, Non-AI-guided pair

The code and the visualization results are stored in the notebooks of this directory. 

 The research questions build on the Phase I findings: age and view position influence prediction, and the predictions of all diseases are strongly correlated, so the model may work as a simple "disease detector".

They are structured in the following way:

## Notebooks
| File | Content |
|---|---|
| [R7 - Age and view inside the model](r7_model_age_view_internal.ipynb) | Visualizations for **How do view and age get into the prediction?** |
| [R8 - Clusters in feature space](r8_does_the_model_form_any_clusters.ipynb) | Visualizations for **Does the model form distinct clusters in its feature space, and do its misclassifications concentrate within specific clusters?** |
| [R9 - Neuron embedding](r9_neuron_embedding.ipynb) | Visualizations for **Do the model's neurons encode pathologies, or patient attributes such as age and view?** |
| [R10 - General sickness axis](r10_general_sickness_axis_age_view.ipynb) | Visualizations for **Does the model rely on a single shared 'sickness' direction rather than disease-specific features?** |
| [R11 - Grad-CAM](r11_gradcam.ipynb) | Visualizations for **Do different pathologies share spatial attribution patterns?** |
| [R12 - Perturbation analysis](r12_perturbation_analysis.ipynb) | Visualizations for **Does manipulating certain regions systematically affect the predictions of certain pathologies?** |

## Plots
| Folder | Content |
|---|---|
| [experiment_plots](experiment_plots) | Static images of the results that are shown in the notebooks of R7, R8 and R9. |
| [html_plots](html_plots) | Interactive HTML plots, e.g. the Grad-CAM similarity explorer of R11 for TP and FP. |

