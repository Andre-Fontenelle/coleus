# Nastran viewer: second adversarial review

Reviewed: `python/coleus/viewer/`, `rust/crates/nastran-sol103/src/viewer.rs` and the editing, solve and sweep code behind them, at
commit 0c06dda. The older app in `web/` and the numerical core of the solver were not in scope. The first review is
[NASTRAN_VIEWER_ADVERSARIAL_REVIEW.md](NASTRAN_VIEWER_ADVERSARIAL_REVIEW.md); IDs continue from there, and its open items U1, U13 and
U15 are not repeated.

Reviewer A looked for bugs, reviewer B for style and UX problems, without seeing each other's work. They then criticized each other's
findings in two more rounds. Neither rejected a finding of the other; what changed was severity, class, scope and the proposed fix. The
coordinator checked the list against the code and reproduced V20 to V25, V27, V29 and V30 with scripts of its own.

Severity: **critical** = crash, lost data or wrong results in ordinary use; **high** = a main feature is broken or misleading in realistic
use; **medium** = wrong in less common use, or with a workaround; **low** = minor or rare. Nothing was rated critical.

Files without a path are in `python/coleus/viewer/static/`. Line numbers are those of commit 0c06dda.

## 1. Bugs and correctness

| ID | Severity | Problem | Where | From |
|---|---|---|---|---|
| V20 | high | After every solve, and after going back to an earlier one, the subcase menu names the first subcase while the modes of another one are shown. The first cannot be chosen directly, as the menu already has it. | `app.js:295` | A1 |
| V21 | medium | Copying a `PSOLID`, or changing the material of "Only this element", drops `CORDM`. With a `MAT9` the frequencies change: 76.6, 84.6, 84.6 Hz became 31.8, 32.2, 76.6 Hz for an identical copy. | `editing.js:202`, `edit.rs:321`, `:551` | A2 |
| V22 | medium | The MAC and the matched modes are wrong if only one of two solves has equal frequencies: 0.50 instead of about 1 for a cantilever whose I1 changed by 2 %. | `_history.py:150` | A3 |
| V23 | medium | The nodal lines of other solves are drawn from their raw shapes, which are arbitrary within equal frequencies. On a square plate the lines of two solves run along opposite diagonals, beside a listed MAC of 1.00. | `_server.py` `run_mode`, `nodal.js` | A3, B round 2 |
| V24 | medium | Results that were solved with changes in Python, and those of a sweep point, are called "Nominal, values of the file" and "The model is as in the file". Copied changes leave the earlier ones out. | `_server.py:81`, `nastran-py/src/lib.rs` | A4 |
| V25 | medium | "Copy changes" gives code that does not run: the import is missing, and the file has no folder. With another file of that name in the working directory, it solves the wrong model without notice. | `_history.py:83`, `_server.py:124` | B4 |
| V26 | medium | Without a GPU, quads and the faces of hexa and penta elements are covered with black speckles (more than half of the pixels). Both edges of a `smoothstep` are equal there, which GLSL leaves undefined. | `scene.js:176` | A6 |
| V27 | low | In the solve history, the comparison and the legend of the nodal lines, unstable modes read "0 Hz". The rigid modes of the reference solve read "0.000002664" beside "Rigid". V9 is incomplete there. | `history.js:103`, `:140`, `app.js:402`, `_server.py:126` | A5, part of B2 |
| V28 | low | A late answer can replace newer model checks, such as the total mass. Only seen with an answer that was held back. | `checks.js:18` | A7 |
| V29 | low | The 2 GB limit for kept results leaves out element forces and stresses, about half of the memory of a shell model. | `_history.py:114` | A8 |
| V30 | low | A card with a value that the solver takes and the edit rules do not cannot be copied: `MAT1` with NU above 0.5 (also if it follows from E and G) or a negative RHO. | `editing.js:202`, `edit.rs:711` | A9 |
| V31 | low | In a sweep in a 900x650 window the element panel shrinks to its heading: 49 of 532 px are visible. | `style.css:293` | part of B6 |
| V32 | low | The legend of the sweep's error map says "from 0 % or less (dark) to 0 % (bright)" if all errors are tiny, and the map still runs to bright yellow. | `sweep.js:332` | B19 |
| V33 | low | If a GIF or picture cannot be made, the reason only goes to the console, also the message "The image is too large." that was written for the user. | `pictures.js:111`, `app.js:722` | B26 |

### Fixes

V20 to V33 are fixed on the branch `viewer-adversarial-review`. For each, a test was written first and failed on the unfixed code;
the comment at each test has the finding. "P" is `tests/test_viewer_page.py` (the page in Chrome, with Playwright), "H" is
`tests/test_viewer_history.py`.

| ID | Tests | Before the fix |
|---|---|---|
| V20 | P `test_subcase_menu_names_the_subcase_shown_after_a_solve` | The menu has entry 0 instead of 2 |
| V21 | P `test_copy_of_a_solid_property_keeps_cordm` | 9.76 / 9.97 Hz (copy) and 10.09 / 10.37 Hz (only this element) instead of 29.907 Hz |
| V22 | H `test_modes_are_matched_if_only_one_solve_has_equal_frequencies`, `test_mac_of_a_group_and_single_modes` | Modes matched as 2, 1, 3, 4 with a MAC of about 0.5 |
| V23 | P `test_nodal_lines_of_equal_frequencies_are_turned_onto_the_shown_mode`, `test_nodal_line_of_a_solve_with_equal_frequencies_is_turned_onto_a_single_mode`, `test_no_nodal_line_if_only_the_solve_shown_has_equal_frequencies` | MAC of the shapes as drawn 0.0061 and 0.921; a line without a warning in the third case |
| V24 | H `test_results_with_settings_from_python_are_not_nominal`, P `test_results_with_changes_from_python_say_so` | The solve is nominal; the page shows no changes |
| V25 | H `test_copied_changes_run_anywhere`, `test_copied_changes_of_a_model_without_a_file_say_what_is_missing` | `NameError: name 'coleus' is not defined`; nothing says that the model is missing |
| V26 | P `test_faces_have_no_black_speckles` | 48,872 of 83,162 pixels nearly black |
| V27 | P `test_unstable_modes_are_marked_in_the_solves`, `test_rigid_modes_of_the_reference_solve_are_marked`, H `test_solves_come_with_flags_of_their_modes` | "0 Hz" in the list and the legend, "0" in the comparison |
| V28 | P `test_late_answer_does_not_replace_newer_model_checks` | Mass 146.19 instead of 202.58; "Not available" for a late error |
| V29 | H `test_size_of_kept_results_has_element_forces_and_stresses` | 48,000 instead of 72,960 bytes |
| V30 | P `test_card_with_unusual_values_can_be_copied` | "NU must be above -1 and at most 0.5.", "RHO must be 0 or above." |
| V31 | P `test_element_panel_can_be_read_in_a_small_window_with_a_sweep` | 51 px high instead of at least 139 px |
| V32 | P `test_error_map_of_a_sweep_without_errors_has_one_color`, `test_error_map_starts_at_the_smallest_error_that_counts` | 6 colors for 6 negligible errors; "from 0 % or less" |
| V33 | P `test_a_picture_that_cannot_be_made_says_why` | No message in the page, only an uncaught error |

Six more tests hold what the fixes must do besides or must not break. P `test_checks_of_results_arrive_after_an_edit` and
`test_error_map_of_a_sweep_with_errors_has_a_scale` also passed before the fixes. The others were only run with the fix: for V21 and
V30, P `test_copies_do_not_depend_on_their_source`, `test_copy_of_a_composite_has_its_plies` and H
`test_copied_cards_are_whole_and_only_their_own_values_are_exempt`; for V24, H
`test_results_without_changes_are_nominal_and_models_of_results_are_as_before`.

Behavior that changed with the fixes:

- The settings have a new key, `copied`, as in `{"PSOLID 3": "PSOLID 2"}`. Such a card starts as the card of the file, with all that is
  on it. The settings also list all of its values, so later changes to the source do not change the copy. Settings without the key
  work as before.
- If plies are removed from a copied `PCOMP`, it is no longer tied to its source, so plies added later start blank. Values outside
  the usual limits that it had from the source are then checked like typed ones.
- Results from `Model.solve` with settings, and from a sweep point, open in the viewer as the original model with these settings as
  changes. They can be reset, and **Copy changes** has them. For this there is a new function,
  `coleus.model_and_settings_of_results`; `model_of_results` is unchanged. Results of `run_bdf_file` are still nominal.
- **Copy changes** has the import and the full path of the file. For a model without a file it says that the model is missing.
- A mode of another solve that is one of several with equal frequencies is turned onto the mode shown before its nodal line is drawn.
  There is no line, and the legend says why, if only the solve shown has equal frequencies.
- Results with many element forces and stresses reach the limit for kept results earlier.
- `Sol103Result.n_bytes` is new.

## 2. Style and UX

The owner chose U24 to U30, U32, U36 to U38, U40, U41, U44 and U45 to U48, and these are done. U31, U33, U34, U35, U39, U42 and U43
were not chosen and are as they were. The tables show the findings as they were written; what was done differs in these points:

- **U26**: "Fit" fits the grids themselves, not the corners of their box, with room for the amplitude. The 30k aircraft now takes 78 % of
  the width and 47 % of the height.
- **U44**: as the owner asked, the page is headed by `TITLE`, else by the name of the file, else by nothing, and never by "NASTRAN SOL
  103". The label of the subcase is no longer part of it. Results know their file for this: `Sol103Result.path`. The headers of the
  `.f06` and `.op2` files and `Sol103Result.title` still have the default title.
- **U47**: the theme colors on canvases come from `style.css`; the colors of selections and markers stay where they are used.
- **U48**: the lines were broken by hand, without a formatter, and only those of the JavaScript. Long lines of `index.html` and
  `style.css` are as they were.

The tests for the UX items are at the end of `tests/test_viewer_page.py` and `tests/test_viewer_history.py`.

Size is that of the suggested change: S = under an hour, M = half a day by a person.

### UX

| ID | Severity | Problem | Suggested change | Size | From |
|---|---|---|---|---|---|
| U24 | medium | Small changes of frequency read "−0.0 %", and frequencies in tables lose zeros at the end ("2.7" beside "2.832"). Showing small changes is what that table is for. | Two significant digits for changes, "0 %" if equal, fixed significant digits in tables. | S | B2 |
| U25 | medium | Ctrl-C in the default blocking mode, or on the command line, drops all changes without a word. `viewer.settings` cannot be reached there. | Print the code of "Copy changes" on exit if there are changes. | S | B3 |
| U26 | medium | "Fit" uses 40 % of the width and 22 % of the height for the 30k aircraft, as it fits a sphere around the model. | Fit the corners of the bounding box, with room for the deformed shape. | M | B5 |
| U27 | medium | At 1440 px the element panel and the side panel cover the front half of the model, and Fit and "Find element" ignore them. | Center on the free part, or make the element panel foldable. `setViewOffset` is already used for picking, so that must change too. | M | B6 |
| U28 | medium | ID labels lie over each other: 41 of 61 element labels on the wing box, 107 of 122 with grid labels on. A half-covered ID reads as another number. | Leave out labels that meet one already placed, for both kinds together, without flicker while animated. | M | B7 |
| U29 | medium | In "Reload file" the answer that drops all changes and solves is preselected, so Enter twice loses them for good. | Put "Keep them" first. | S | B9 |
| U30 | medium | "Assign property" is silent about typed IDs that do not exist. The list of changes does not say which elements were changed, or their old property. | Report unknown single IDs and empty ranges (gaps in a range are normal). Show the old property and the first IDs. | S-M | B10 |
| U31 | low | The comparison gives a change in frequency for modes that do not correspond ("+491.8 %" at a MAC of 0.00). Only seen with an extreme edit. | Leave out the change below a MAC of 0.5. | S | B1 |
| U32 | low | The command "Copy changes" gives no sign that it copied when the panel is closed. | A short notice, also for U40. | S | B4 |
| U33 | low | Results that are out of date are announced as "Settings changed", also after changing a thickness. "Solve again" is offered even if the solve is still stored. | "Results are out of date", and "Show solve 1" if it is stored. | S | B8 |
| U34 | low (choice) | One element can set the scale of the strain energy, so that the rest is one color. | An adjustable upper limit or a logarithmic scale. | M | B11 |
| U35 | low | A solve that finds no modes ends with "Mode: none" and no message; the controls for shapes and the GIF stay on. | "No modes between … and … Hz", per subcase. Keep a highest frequency of 0 possible: it finds rigid-body modes. | S | B12 |
| U36 | low | The button that cancels a solve reads "× Solving… 28 %", and screen readers are told every 0.3 s. | "Cancel" in the progress panel, and the percentage outside the live region. | S | B13 |
| U37 | low | `python -m coleus.viewer deck.bdf` prints nothing while it solves (36 s for the 30k aircraft). | Use `verbose=True`. | S | B14 |
| U38 | low | The palette does not find properties and materials by ID ("PCOMP 10"). In the list of a card, "Solve now" is preselected above the values. | Add them; move "Solve now" to the end. | S | B15 |
| U39 | low (choice) | Escape only closes the palette, not the selection, side panels or section cut. | Close the selection first, then the panel. | S | B16 |
| U40 | low | Undo and redo with the keyboard do not say what changed. | "Undone: PSHELL #11 T" for a moment. | S | B17 |
| U41 | low | The inertia matrix does not say its point, axes and sign convention; the second number of the strain energy has no name; round-off is shown as data ("-0.000001086"). | Name them; round relative to the size of the model. | S | B18 |
| U42 | low | Selecting an element does not mark its group or scroll to it. | Mark the row and bring it into view. | S-M | B20 |
| U43 | low | Zeros on the highlighted row of the mode overview have a contrast of 2.0:1. | A lighter gray there. | S | B21 |
| U44 | low | A deck without `TITLE` is headed by its file name until it is solved, then by "NASTRAN SOL 103". | Treat the default title as empty. | S | AU1 |

### Code style

| ID | Severity | Problem | Suggested change | Size | From |
|---|---|---|---|---|---|
| U45 | low | `applyColor` in `app.js` sets the shader, builds the legend, loads nodal lines and updates two panels. The code that sets a view is there five times, seven commands twice, and `isSolving()` reads the state from a button. | A `legend.js`, one function per repeated piece, the solve in `state`. | M | B22 |
| U46 | low | Comments that are misplaced (`common.js:28`) or no longer true (`scene.js:1-4`: buffers "never change"). | Correct them. | S | B23 |
| U47 | low | `short`, the names of the stages, `duration` and some colors are kept in two places. | One place each. | S | B24 |
| U48 | low (choice) | 58 lines are longer than 160 characters, up to 297. | A formatter. | S | B25 |

## 3. Where the reviewers differed

- **V26** (A low, B medium): medium, by the coordinator. For those it meets, such as on a virtual machine, more than half of the model is black.
  On the GPU that was tried nothing is wrong.
- **V21** went from high to medium by both, as it needs a `MAT9` with a `CORDM` that is not basic.
- **V31 and V32** are bugs and not style, as values cannot be read and a legend is false as printed.

## 4. Not confirmed, not fixed

- **B27:** the background of the view is black instead of dark blue from loading until the first interaction, in 7 of 8 loads in headless
  Chrome on a GPU. Nobody has seen it in a normal window; one look settles it.

## 5. Not covered

Safari, Firefox, Windows, high-density screens and touch; other GPUs than an Apple M1; a real screen reader; loss of the WebGL context and
memory over long sessions. Effective mass and mass properties were not computed again independently, as the project's tests cover them.
