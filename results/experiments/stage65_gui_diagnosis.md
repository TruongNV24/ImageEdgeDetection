# Stage 6.5.2.1 - GUI Experiment Runner Diagnosis

**Diagnosis date:** 2026-11-28

## 1. Scope and Verdict

The relevant GUI and runner paths were inspected in `ui/app.py`, `ui/components.py`, `ui/processing.py`, `ui/exports.py`, and `tests/test_ui_experiments.py`. No code was changed, no experiment was started, and the running GUI was not closed or restarted.

**Most likely cause:** a UI automation input-delivery/activation limitation, not a confirmed application defect.

The GUI automation was bound to the running window titled `ImageEdgeDetection | Scientific Image Studio` owned by the project's Python process. The visible OFF selector and Run Dataset Experiments button were targeted from that window's screenshot. The tool reported the click actions as completed, but the GUI visibly remained in AUTOMATIC mode and did not show the experiment confirmation dialog.

This evidence is insufficient to establish whether Tk received those click events. There is no source-code evidence that the mode callback or run-button callback is missing. Manual interaction has not been tested, so it cannot yet be confirmed as a bypass.

## 2. Framework and Mode State

The desktop application uses **CustomTkinter (`customtkinter`) on Tkinter**:

- `ui/app.py` imports `customtkinter as ctk` and Tkinter variables/dialogs.
- The application creates a `CTk` root window.

The preprocessing selector is a `CTkSegmentedButton` with values `OFF`, `MANUAL`, and `AUTOMATIC`. It is bound to `preprocessing_mode_var` and its `command` is `_on_preprocessing_mode_change`.

The callback:

1. rejects values outside the three supported uppercase labels;
2. sets `preprocessing_mode_var`;
3. enables or disables manual method/parameter controls;
4. invalidates stale processing results;
5. refreshes the preview;
6. updates button states and the status text.

The controls should be editable as follows:

- OFF: optional method and parameters disabled.
- MANUAL: method and parameters enabled.
- AUTOMATIC: optional method and parameters disabled.

The code initializes the mode variable to OFF. The running GUI was visibly in AUTOMATIC during the earlier interaction. That is consistent with the already-running UI state having been changed after initialization; it does not, by itself, indicate a source defect.

## 3. Run Button and Confirmation Flow

`ui/app.py` creates the `Run Dataset Experiments` `CTkButton` with its command set to `_run_dataset_experiments`. Its state is disabled only while an image-processing run, dataset experiment, or export is marked active.

The run callback first returns silently if `_active_run_id`, `_experiment_running`, or `_export_in_progress` indicates a busy operation. Otherwise it:

1. checks that the discovered dataset has 36 images and no missing categories;
2. reads the current preprocessing mode and MANUAL configuration;
3. rejects MANUAL if no enabled method other than None is selected;
4. calculates the run count and output directory;
5. calls `messagebox.askyesno(...)` with the run details.

When mode is AUTOMATIC, there is no MANUAL-method validation. If the callback is entered and the dataset is complete, the confirmation dialog should be reached. If the dataset is incomplete or MANUAL is invalid, the code displays an error dialog rather than silently returning.

After confirmation, the callback reserves a unique output directory and starts the runner in a background thread. The confirmation dialog is therefore before any experiment execution.

## 4. Potential Blocking Conditions

| Candidate | Source behavior | Evidence available |
|---|---|---|
| Busy-state guard | Silently returns before validation/dialog if a processing run, experiment, or export is active. | No visible progress indicator or export dialog was seen, but the private runtime flags were not inspectable. Cannot fully rule out. |
| Incomplete dataset | Shows a dataset-incomplete error dialog, then returns. | Dataset Explorer displayed category groups and the prior audit found 36 source images. Runtime `snapshot` values were not directly inspectable. No error dialog was visible. |
| Invalid MANUAL settings | Shows a validation error. | The GUI was in AUTOMATIC mode when inspected, so this check should not block AUTOMATIC. |
| Existing modal | Could prevent normal interaction or obscure the expected prompt. | No modal was visible in the observed window. No modal was present in the window inventory. |
| Callback exception before dialog | There is no broad try/catch around the pre-dialog calculations. | No exception text or console output was available. No dialog appeared. Cannot rule out without runtime traceback. |
| UI automation did not deliver the click to the widget | Would leave the visible mode and page unchanged without invoking callbacks. | Click calls were reported completed, but the app state and screenshot did not change. This is the strongest explanation supported by the observation. |

`ui/processing.py` and `ui/exports.py` are downstream of button interaction; neither is called before the run confirmation prompt. Their processing/export behavior does not explain why the mode selector or run button failed to respond.

`ui/components.py` contains presentation/chart helpers and image panels; no mode-selector or dataset-run event interception was found there.

## 5. Automation Target Assessment

The automation targeted the open window whose title matched the ImageEdgeDetection application, and the screenshot showed the expected Dataset Explorer, preprocessing selector, and Run Dataset Experiments control. No other ImageEdgeDetection window was listed. This makes a wrong-window selection unlikely.

The click attempts on OFF and the visible run button returned success from the automation API, but the selector remained visibly on AUTOMATIC and no prompt appeared. A completed automation action is not proof that the Tk widget's command callback executed. No callback-specific state was exposed through the UI accessibility tree.

**Conclusion:** the target window was likely correct; successful event delivery to the widgets was not verified. The current evidence favors an automation/control-delivery limitation over a source-level defect.

## 6. Logs and Tests

`ui/app.py` uses a module logger and logs preview, processing, export, and experiment-thread exceptions through `LOGGER.exception(...)`. The inspected files do not configure a file handler or specify an application log file. The Python process console/stderr was not available through this diagnosis, and no traceback was observed in the GUI.

`tests/test_ui_experiments.py` tests that `_next_experiment_output_directory()` returns a new timestamped directory and avoids a collision by adding a suffix. It does not instantiate the GUI or test the mode selector, run-button callback, dialog, or busy-state guards.

Thus, existing tests support collision-safe directory naming but do not diagnose UI event delivery.

## 7. Manual Interaction and Additional Evidence Needed

Manual interaction is a plausible bypass because both widgets have explicit callbacks and no missing command binding was found. However, manual interaction has not been tried, so the bypass is **not confirmed**.

To establish the root cause without running an experiment:

1. A user should manually click OFF and verify that the selector changes and the status text reports the new mode.
2. A user may then inspect the run-button flow only up to the confirmation prompt; do not confirm the run.
3. If manual clicks also fail, capture the GUI status text and Python console/stderr traceback, and determine whether a modal or a non-idle busy flag is present.
4. If manual clicks work but automation clicks do not, the issue is the automation interaction path, not the application callback wiring.

The GUI should not be restarted merely for this diagnosis.

## 8. Smallest Recommended Fix

No source-level fix is justified by the current evidence.

If manual clicks work, no application change is required; run the experiments through manual GUI interaction or repair the automation targeting/input method separately.

If manual clicks fail, first collect the missing runtime evidence above. If testing reveals that busy flags remain set or callback exceptions occur, fix that specific state/error path. A focused GUI smoke test for mode changes and for reaching the confirmation prompt would then be a reasonable minimal safeguard, but should follow confirmation of an application defect.

## 9. Experiment Status

No OFF, MANUAL, or AUTOMATIC dataset experiment was started during this diagnosis. No run directory, CSV, summary, or PNG result was created or modified. The previous CLI dataset and all existing experiment outputs remain untouched.
