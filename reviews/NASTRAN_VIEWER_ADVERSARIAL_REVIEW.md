# Nastran viewer: adversarial review

Reviewed: `nastran_viewer/`, `rust/crates/nastran-sol103/src/viewer.rs` and the editing and sweep code behind
them, at commit 1146388. The older app in `web/` and the numerical core of the solver were not in scope.

Reviewer A looked for bugs, reviewer B for style and UX problems, without seeing each other's work. They then
criticized each other's findings in three rounds. The last column gives their original numbers. No finding was
rejected outright by the other reviewer; what changed was severity, scope and the proposed fix.
The coordinator checked the list against the code and reproduced V1, V3, V4 (lost edit), V8, V10, V14, V17 and V18
independently.

Severity: **high** = a main feature is broken or misleading in realistic use; **medium** = wrong in less common use,
or with a workaround; **low** = minor or rare. Nothing was rated critical in the end.

`app.js`, `scene.js`, `sweep.js`, `capture.js`, `palette.js` and `style.css` are in `nastran_viewer/static/`.
Line numbers are those of commit 1146388.

## 1. Bugs and correctness

| ID | Severity | Problem | Where | From |
|---|---|---|---|---|
| V1 | high | Assign a property to an element whose PID is undefined, solve, then reset the change: `/api/info` fails from then on. The page is dead, also after loading it again. | `_server.py:111-123`, `:404` | A1 |
| V2 | high | The element panel keeps the values of the sweep point or subcase in which the element was selected. In a sweep, E and G are those of another point; with results of different runs, the property is that of the other run. | `app.js:92`, `:156`, `:1091` | A2, A3 |
| V3 | high | IDs of 8 digits are rounded to 7 in the element panel: `REFGRID 12345678` is shown as 12345680, which can be another existing grid. | `app.js:17`, `:1027`, `:1139` | A4 |
| V4 | medium | Two pages on one viewer: after one solves, the other shows old frequencies with the new mode shapes and no notice; an edit in one silently discards those of the other. | `app.js:234`, `_server.py:180`, `:219` | A5, A6, F1 |
| V5 | medium | After "Reload file", or a change to a subcase with another mesh, an element that nobody selected stays highlighted. | `app.js:106` | A7 |
| V6 | medium | After "Reload file" with the shape animated, going to an ID throws a TypeError and the camera does not move. | `app.js:1324-1337` | A8 |
| V7 | medium | After assigning a property to solids, the faces between groups are still those of the old property until the next solve: solids look hollow, and an inner element that was just reassigned is not drawn at all when the rest is hidden. | `viewer.rs:544`, `app.js:758` | A9 |
| V8 | medium | A `MAT1` with one of E and NU blank is edited as if NU and E were on the card and G blank. Frequencies differ from those of the same edit in the file (1.8 % and 8.6 % in the cases tried). A sweep of E or NU moves a G that is on the card, against `docs/reduced_basis_sweep.md`. | `nastran-bdf/src/lib.rs:629`, `edit.rs:385`, `sweep.rs:83` | A10 |
| V9 | medium | An unstable mode (negative eigenvalue) is shown as a plain "0 Hz", with "No problems found". Its strain energy reads "No strain energy" for all elements, and it breaks the bars of all modes in a sweep's Sensitivity tab. | `_server.py:282`, `:334`, `sweep.js:339` | A11 |
| V10 | medium | With a narrow frequency range, the ticks of the sweep chart have 16 digits and are cut off: a mode at 0.73 Hz is on an axis from "65012" to "99404". | `sweep.js:38` | A16 |
| V11 | medium | Copied pictures and GIFs colored by strain energy or displacement magnitude show the selected element in a color that means a high value in the legend of the same picture. See U1 for the screen. | `scene.js:107`, `app.js:1579`, `:1621` | A17, part of B1 |
| V12 | medium | If a mode fails to load, the sidebar names the new mode while the old one is drawn. The panel then gives the old mode's energy as that of the new one, and a GIF is named after the wrong mode. | `app.js:72`, `:164` | F2, A18 |
| V13 | low | An edit made while the page loads the results of a solve is lost from the page, and by the next edit also from the server. The window is short; it was only hit with an artificial delay. | `app.js:206` | A5 |
| V14 | low | `Viewer.close()` keeps answering on connections that are already open, and can even start a solve. | `__init__.py:43`, `_server.py:357` | A12 |
| V15 | low | With results that have no modes, every click on an element gives an error. | `app.js:1106` | A13 |
| V16 | low | In a sweep, strain energies that were requested for points already left are all computed before the one that is wanted. | `_sweep.py:131` | A14 |
| V17 | low | `MID4` of a `PSHELL` is dropped without notice when the property is copied, and cannot be edited. | `edit.rs:444`, `app.js:412` | A15 |
| V18 | low | A model without mass gets a center of gravity at 0, 0, 0, which is also drawn. | `app.js:691`, `:724` | F3, A19 |
| V19 | low | Any TypeError in a loading step is reported as "The viewer is no longer running." No natural trigger is known. | `app.js:54` | B21, A20 |

### Fixes

V1 to V19 are fixed on the branch `viewer-review-fixes`. For each, a test was written first and failed on the unfixed code; the
comment at each test has the finding. The coordinator ran the new tests against commit 1146388 and its own build of the
extension: 46 cases fail there, at least one for each of V1 to V19, and all pass now. "P" is `tests/test_viewer_page.py` (the page in
Chrome, with Playwright), "T" is `tests/test_viewer.py`.

| ID | Tests | Before the fix |
|---|---|---|
| V1 | T `test_undefined_property_can_be_assigned_solved_and_reset`, `test_internal_error_after_a_change_is_reported` | 404 `('PSHELL', 99)` for good; connection closed without an answer |
| V2 | P `test_element_panel_follows_the_point_of_a_sweep`, `..._follows_the_subcase`, `..._shows_no_values_of_another_point_meanwhile` | E 2e10 instead of 2e11; T 0.01 instead of 0.05 |
| V3 | P `test_long_ids_are_shown_in_full` | 12345680 for 12345678 |
| V4 | P `test_page_notices_that_another_one_solved`, `test_edit_does_not_discard_that_of_another_page` | 1.382 Hz instead of 0.691 Hz; the other page's edit gone |
| V5 | P `test_nothing_is_highlighted_after_the_mesh_changed` | element 2 highlighted |
| V6 | P `test_going_to_an_id_works_after_a_reload_of_an_animated_model` | "Cannot read properties of null (reading 'disp')" |
| V7 | T `test_assigning_a_solid_updates_the_faces_between_groups`, P `test_reassigned_solid_is_drawn_when_the_others_are_hidden` | 0 faces instead of 6 |
| V8 | T `test_material_with_a_blank_constant_is_edited_like_the_file`, `test_sweep_keeps_the_constants_that_are_not_varied`, P `test_the_blank_constant_of_a_material_is_the_one_marked_auto` | other frequencies than those of the edited file; G not kept in sweeps |
| V9 | T `test_unstable_modes_are_reported`, P `test_unstable_modes_are_marked`, `test_sensitivities_with_an_unstable_mode` | "0 Hz", no warning, "NaN %" |
| V10 | P `test_ticks_of_a_narrow_frequency_range_fit` | "0.6620593629165012", starting 88 px left of the chart |
| V11 | P `test_selection_does_not_change_the_colors_of_results_in_pictures` | pixel 47,45,30 instead of 23,24,45 |
| V12 | P `test_page_goes_back_to_the_mode_that_is_drawn`, `..._to_the_subcase_that_is_drawn` | "Mode 7 of 10" with mode 8 drawn |
| V13 | P `test_edit_while_results_are_loaded_is_kept` | the edit missing in the page |
| V14 | T `test_closed_viewer_does_not_answer_on_open_connections` | 200 after `close()` |
| V15 | P `test_elements_can_be_selected_without_modes` | "mode 0 out of range (n_modes = 0)" |
| V16 | T `test_only_the_last_point_wanted_is_computed` | points 0 to 4 computed instead of 0 and 4 |
| V17 | T `test_mid4_can_be_seen_and_made_blank`, P `test_copy_of_a_shell_property_keeps_mid4` | no `MID4` |
| V18 | T `test_model_without_mass_has_no_center_of_gravity`, P `test_no_center_of_gravity_without_mass` | 0, 0, 0 |
| V19 | P `test_errors_of_the_page_are_not_taken_for_a_lost_server` | "The viewer is no longer running." |

Behavior that changed with the fixes:

- An edit from a page that is behind is refused with a message, and the page then shows the present values. This also holds for two
  edits sent from one page before the first is answered.
- "Solve" and "Reload file" do not check this: a page that is behind can start them, with the settings the server has.
- The selected element is not marked in pictures colored by displacement or strain energy. On screen nothing changed (U1).

### Outside the viewer, not fixed

- **Parser, low to medium (F4):** a `MAT1` with E = 2e11, G = 2.7e10 and NU blank is read with NU = 2.70 and no warning.
  All its modes come out unstable. With V9 fixed the viewer at least shows that; the missing warning belongs in the deck reader.

## 2. Style and UX

After these were judged, all were addressed except **U1**, **U13** and **U15**, which are unchanged. Two were done
differently from the suggestion below: for U6 there is also a "Solve settings" button, only while the model is unsolved;
for U14 the viewer keeps every solve with its frequencies and MAC, and a click goes back to its settings. The tests in
`tests/test_viewer_history.py` and `tests/test_viewer_page.py` name the item they are for. Size is that of the suggested change.

| ID | Severity | Problem | Suggested change | Size | From |
|---|---|---|---|---|---|
| U1 | high | The selected element is painted yellow on screen, which in the strain energy and magnitude colors looks like a high value (0.15 % looks like the top quarter of a 45 % scale). The panel has the true value. | Mark the selection by its edges, at least when colors show a result. The look is a choice. | small-medium | B1 |
| U2 | high | Nothing on the main screen says that the model, or its solved results, differ from the file. The notice only shows between an edit and the next solve. | A permanent "Modified: 3 changes" line under the title. | small | B2 |
| U3 | high | There is no undo. One Enter can reassign thousands of elements, which merges their groups; the only bulk way back drops every other edit. "Reload file" drops edits and results without asking. | "Undo last change"; ask before Reload if there are edits; say how many elements will change, not how many match. | small-medium | B4 |
| U4 | medium | There is no list of changes, and "changed" also marks everything that uses an edited material (60 of 60 properties in one test). | A list with one row per edit, each with a reset; "material changed" for indirect ones. | medium | B3 |
| U5 | medium | Edits cannot be copied out of the viewer and are lost when Python ends. | "Copy changes" and a read-only `viewer.settings`. | small | B5 |
| U6 | medium | On an unsolved model, solving and editing are only in the command palette. | A Solve button in the empty results area, an Edit link on groups. | small | B6 |
| U7 | medium | In the element panel PID and MID can be edited, but not T, E and the others. | Make the card heading open its list of values, and say how many elements it affects. | small | B7 |
| U8 | medium | The prompt for a value does not name the card ("T. Enter saves, Esc closes."), and the palette shows no way back. | A breadcrumb line such as "Edit property > PSHELL #11 > T". | small | B8 |
| U9 | medium | Pictures and GIFs do not say which model, mode and frequency they show. (Low: small displacements are nearly white on a white page; file names lack the model.) | An optional caption and an optional dark background. | small-medium | B10 |
| U10 | medium | With many properties a group cannot be located: 12 colors repeat, and two of them look the same with deuteranopia. | Highlight a group while the pointer is on its row; replace colors that are too close. | small-medium | B11 |
| U11 | medium | With the overview open, a 900 px window leaves 190 px for the model, and 700 px leaves none. Controls overlap. | Let the overview lie over the view; a sidebar that can be collapsed. | medium | B12 |
| U12 | medium | In a sweep, "Mode 2" and "Track 3" can be the same thing on screen. | "Mode 2 (track 3)" where they differ. | small | B13 |
| U13 | medium | The view cannot take the keyboard focus, errors and notices are not announced to screen readers, swatches are 12 px, and zeros in the overview have a contrast of 3.5:1. | Roles, a larger hit area, a lighter gray; keys for the camera. | small, keys medium | B17 |
| U14 | low | No comparison of frequencies before and after an edit. | Two lists, or pairs matched by MAC. Not by mode number, as modes can swap. | medium | B9 |
| U15 | low | Displacements in the legend have no stated normalization. | A note in the legend or its tooltip. | small | B14 |
| U16 | low | IDs in warnings are not links, and "11 problems" stood for 67. | Links and the true number. | small | B15 |
| U17 | low | The command line shows a traceback for `--help`, a missing file and a deck that cannot be solved. | argparse, a one-line error, an option not to solve. | small | B16 |
| U18 | low | `app.js` has 1814 lines and about 15 concerns; the pattern to change settings is there 7 times. | Move editing to a file of its own, best together with U3 or U4. | medium | B19 |
| U19 | low | `el` and `withHash` are defined twice, the table of elements and properties is in both `app.js` and `_server.py`, and the comment on COMMANDS is in the wrong place. | A small shared file; send the table with `/api/info`. | small | B20 |
| U20 | low | A saved sweep shows no element values and does not say why. | One line in the panel. | small | B22 |
| U21 | low | " - DEFAULT" is added to the title after solving, and results of different runs can have identical entries in the subcase menu. | Drop DEFAULT; number equal names. | small | B23 |
| U22 | low | `GRDPNT = -1` in a deck is shown as "Origin" and cannot be typed again. | Show and accept it, or say what it means. | small | A |
| U23 | low | Values of a tapered `PBEAM` are averages over its stations, which only the checks say. Seen by A; not confirmed by B. | A note in the panel. | small | A |

That the viewer only has a dark appearance (B18) was dropped as a design choice.

### Where the reviewers did not end up at the same severity

The coordinator decided these after the last round, in which the two had again changed places:

- **U3** (A medium, B high): high, as edits exist only in the viewer and one keystroke can cost all of them.
- **U13** (A medium, B low): medium, as the agreed scale includes "excludes some users". The low contrast is only that of the zeros.
- **V11** (A a separate bug, medium; B one with U1, high): split. That a picture contradicts its own legend is wrong whatever the
  selection looks like, and can be fixed alone. The look on screen is a choice, so it is in this section.

### Works well, and should stay

Values with "(file: ...)" and "(solved: ...)"; validation messages that name the field and limit; keeping camera and groups after
a solve; finding, selecting and framing by ID; the search and roles of the palette; the color ramps.

## 3. Not covered

Safari, Firefox, Windows, high-density screens and touch; a real screen reader; picking and dragging with a real pointer; models
above about 13,000 elements in the page; loss of the WebGL context and memory over long sessions; settings above the server's 10 MB limit;
decks with only SPOINTs.
