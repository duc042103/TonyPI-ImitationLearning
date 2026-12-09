"""Build the ten-page TonyPi stair task report from the available evidence."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "final_report.pdf"
NAVY = colors.HexColor("#10253F")
BLUE = colors.HexColor("#2678B8")
CYAN = colors.HexColor("#50C5D8")
PALE = colors.HexColor("#EAF3F8")
INK = colors.HexColor("#213447")
MUTED = colors.HexColor("#5B6B7B")
GRID = colors.HexColor("#D9E3EA")


def footer(canvas, doc):
    canvas.saveState()
    w, _ = A4
    canvas.setStrokeColor(GRID)
    canvas.line(18 * mm, 15 * mm, w - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, "TonyPi Pro stair task | Evidence-limited project report")
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"{doc.page} / 10")
    canvas.restoreState()


def build_pdf():
    OUT.parent.mkdir(exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover", fontName="Helvetica-Bold", fontSize=26,
        leading=31, textColor=NAVY, alignment=TA_LEFT, spaceAfter=8))
    styles.add(ParagraphStyle(name="Deck", fontName="Helvetica", fontSize=12,
        leading=17, textColor=MUTED, spaceAfter=10))
    styles.add(ParagraphStyle(name="H1x", fontName="Helvetica-Bold", fontSize=16,
        leading=20, textColor=NAVY, spaceBefore=2, spaceAfter=7))
    styles.add(ParagraphStyle(name="H2x", fontName="Helvetica-Bold", fontSize=10.5,
        leading=13, textColor=BLUE, spaceBefore=5, spaceAfter=3))
    styles.add(ParagraphStyle(name="Bodyx", fontName="Helvetica", fontSize=8.7,
        leading=12.1, textColor=INK, spaceAfter=4))
    styles.add(ParagraphStyle(name="Smallx", fontName="Helvetica", fontSize=7.6,
        leading=9.6, textColor=INK, spaceAfter=2))
    styles.add(ParagraphStyle(name="Tinyx", fontName="Helvetica", fontSize=6.8,
        leading=8.3, textColor=INK))
    styles.add(ParagraphStyle(name="Callout", fontName="Helvetica-Bold", fontSize=9,
        leading=12.2, textColor=NAVY, backColor=PALE, borderPadding=7,
        spaceBefore=4, spaceAfter=7))
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=18*mm,
        leftMargin=18*mm, topMargin=17*mm, bottomMargin=21*mm,
        title="TonyPi Pro Stair Task - Project Report", author="TonyPi project team")
    story = []

    def p(text, style="Bodyx"):
        return Paragraph(text, styles[style])

    def heading(title, subtitle=None):
        story.append(p(title, "H1x"))
        if subtitle:
            story.append(p(subtitle, "Smallx"))

    def section(title, text):
        story.extend([p(title, "H2x"), p(text)])

    def table(rows, widths, font="Smallx", header=True):
        cells = [[p(str(cell), "Tinyx" if font == "Tinyx" else font) for cell in row]
                 for row in rows]
        t = Table(cells, colWidths=widths, repeatRows=1 if header else 0,
                  hAlign="LEFT")
        commands = [
            ("GRID", (0,0), (-1,-1), .45, GRID),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 5),
            ("RIGHTPADDING", (0,0), (-1,-1), 5),
            ("TOPPADDING", (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ("ROWBACKGROUNDS", (0,1 if header else 0), (-1,-1), [colors.white, colors.HexColor("#F5F8FA")]),
        ]
        if header:
            commands += [("BACKGROUND", (0,0), (-1,0), NAVY),
                         ("TEXTCOLOR", (0,0), (-1,0), colors.white)]
        t.setStyle(TableStyle(commands))
        return t

    # 1. Task definition and report map
    story.extend([Spacer(1, 10*mm), p("TONYPI PRO  /  PROJECT REPORT", "Smallx"),
                  Spacer(1, 3*mm), p("Learning a stair-climbing policy", "Cover"),
                  p("Task definition, six project steps, policy evaluation and team contributions", "Deck")])
    story.append(table([
        ["Project", "TonyPi Pro supervised stair traversal"],
        ["Task", "Approach the stair structure, climb to the landing, cross, descend and stop at the marked finish."],
        ["Platform", "TonyPi Pro; Raspberry Pi 5; two camera views; IMU; bus servos and controller board."],
        ["Evidence status", "Interim capture and proposed trial criteria are documented. Final dataset, training record, checkpoint and physical trial outcomes have not yet been supplied."],
    ], [30*mm, 142*mm]))
    story.extend([Spacer(1, 5*mm), p("Task definition", "H2x"),
        p("The project develops and assesses a learned robot control policy for a fixed stair course. A trial starts from the agreed floor marker and start pose. The robot must approach the first riser, climb, cross the landing, descend, and reach the finish marker. The course geometry, start pose, surface, reset method and task direction must remain fixed across the ten planned trials."),
        p("Primary evaluation target", "H2x"),
        p("The interim presentation proposes 10 physical trials, a 45-second time limit per trial, and at least 8 successful trials. These are protocol criteria from the project slide, not measured results. A successful trial requires the robot to reach the finish within 45 seconds without falling and without a human recovery or physical intervention.", "Callout"),
        p("Report structure", "H2x"),
        p("Pages 2-7 follow Steps 1-6. Pages 8-9 define and tabulate trial evaluation. Page 10 records individual contributions, reproducibility information and outstanding evidence."), PageBreak()])

    # 2. Step 1
    heading("Step 1 | Define the task and criteria", "Freeze the course and outcome rules before comparing policies")
    section("Task sequence", "1) Start at the marked pose. 2) Approach the first stair. 3) Climb to the top landing. 4) Traverse the landing. 5) Descend. 6) Stop inside the marked finish area. A spotter records the end state and does not guide the robot during an autonomous run.")
    section("Trial-level pass rule from the slide", "Pass = finish area reached in no more than 45 seconds, with no fall and no human recovery or physical correction. Any fall, manual repositioning, human push/support, emergency stop, or failure to finish before 45 seconds is a trial failure. Record the failure stage even if the robot later reaches the finish after assistance.")
    story.append(table([
        ["Criterion", "Operational definition", "How to record"],
        ["Completion", "Finish marker reached within the fixed course boundary", "Pass / fail; end marker evidence"],
        ["Time limit", "Elapsed time from start cue to finish; maximum 45 s", "Seconds; timeout if >45 s"],
        ["Fall", "Robot loses stable support or needs a person to prevent a fall", "Yes / no; stage and timestamp"],
        ["Intervention", "Any human contact or manual correction needed to continue", "Yes / no; action and reason"],
        ["Aggregate pass", "At least 8 of 10 trials pass the trial-level rule", "Pass count / 10 and percentage"],
    ], [28*mm, 88*mm, 56*mm]))
    section("Controls for a fair comparison", "Use the same stair geometry, start location and pose, robot configuration, operator instructions and timeout for each run. Record direction and surface conditions. If a fault makes the setup invalid before motion begins, mark the run invalid with a reason and repeat only under the agreed protocol; do not silently remove a failed run.")
    story.extend([p("Protocol boundary: the slide defines the 10 / 45 s / 8-of-10 target. Other course measurements and reset rules remain to be confirmed from the final test sheet.", "Callout"), PageBreak()])

    # 3. Step 2
    heading("Step 2 | Prepare the robot and test environment", "Hardware, software and safe operating conditions")
    section("Robot platform", "The project materials identify a TonyPi Pro with Raspberry Pi 5, head and leg cameras, an IMU, bus servos and a Hiwonder controller. The robot-side code uses V4L2/OpenCV for camera input and the vendor board SDK through the serial link. The camera mapping is tied to USB paths 0:2 and 0:1; keep the cameras in those ports unless the configuration is updated and rechecked.")
    section("Software arrangement", "Ubuntu 64-bit ARM is the expected Pi environment. System packages provide Python, OpenCV and device utilities; a virtual environment provides Python dependencies. The vendor Hiwonder SDK is supplied by the approved robot image rather than this repository. A training workstation validates data, trains the model and exports a model plus matching metadata. The Pi runs collection or deployment. An operator laptop on the same Wi-Fi/LAN views the status page, normally on port 8080.")
    story.append(table([
        ["Link", "Connection and check"],
        ["Head camera -> Pi", "USB port 0:2; verify stable /dev/v4l/by-path mapping and live image."],
        ["Leg camera -> Pi", "USB port 0:1; verify live image and orientation."],
        ["Servos and IMU -> board -> Pi", "Read through board SDK /dev/ttyAMA0; avoid another process reading the same serial stream."],
        ["Pi -> workstation", "Copy validated episode data for training; retain dataset version and checksums."],
        ["Pi -> operator laptop", "Same Wi-Fi/LAN; open the URL printed by the running script."],
    ], [43*mm, 129*mm]))
    section("Readiness and safety", "Before recording or movement, verify camera identity, plausible sensor values, robot stance, clear route, spotter, stop word and hardware stop. Start deployment in observation-only mode. Do not enable motion until the exact model, metadata and safety limits are confirmed.")
    story.extend([p("The presentation notes a difference between a 17-DOF platform description and 16 recorded servo channels. Confirm the deployed robot and dataset channel count before final submission.", "Callout"), PageBreak()])

    # 4. Step 3
    heading("Step 3 | Collect demonstrations", "Teleoperated examples for each stage of the stair task")
    section("Collection sequence", "Use the approved joystick controls to demonstrate approach, ascent, landing traversal and descent. Begin every episode from the same documented start state. Keep the course and camera positions fixed. End or cancel an episode using the controller cues documented in the recorder; inspect the saved episode before starting another.")
    section("Recorded streams", "The project source describes synchronized head and leg camera frames, servo positions, six-axis IMU readings, command labels and episode information. The Pi recorder configures 640 x 480 YUYV capture at 15 fps and applies fixed image rotations. Timestamps and episode boundaries must be retained so the observations and action labels can be aligned.")
    story.append(table([
        ["Evidence item", "Interim value", "Interpretation"],
        ["Pilot episode", "669 frames; 44.5 s; 15 fps", "One sample episode documented in the week-two material"],
        ["Camera views", "Head and leg cameras", "Pilot view evidence; not proof of full dataset coverage"],
        ["Dataset size", "Not supplied", "Insert final episode count, duration and version after data upload"],
        ["Demonstration coverage", "Approach / stair motion shown in project plan", "Confirm each required task stage in final dataset"],
    ], [38*mm, 47*mm, 87*mm]))
    section("Collection quality", "Use clear demonstrations with complete stair transitions and consistent resets. Mark incomplete or corrupted episodes rather than treating them as valid training examples. Preserve raw recordings and store operator, task direction, session date, robot setup and any interruptions with the episode metadata.")
    section("Evidence boundary", "The 669-frame episode is pilot evidence only. It does not establish the final number of episodes, class balance, successful stair coverage or the policy's later physical performance.")
    story.append(PageBreak())

    # 5. Step 4
    heading("Step 4 | Validate and prepare the dataset", "Check alignment and completeness before training")
    section("Structural validation", "Confirm episode count, frame count, task labels, file readability and expected schema. Check that timestamps are monotonic and that both cameras, state measurements and action labels are present for each usable time step. Detect duplicated frames, dropped frames, missing labels and incomplete episode termination.")
    section("Signal and semantic validation", "Review both camera views for usable images and correct orientation. Inspect servo and IMU ranges for constant, clipped or implausible values. Compare commanded actions with observed state changes and video timing. Confirm that start, stair ascent, landing traversal and descent are represented in the approved split.")
    story.append(table([
        ["Check", "Evidence to retain", "Reject or investigate when"],
        ["Stream synchronization", "Timestamp alignment summary / plots", "Camera, action and sensor streams drift or have missing intervals"],
        ["Episode boundaries", "Validator output and episode list", "Start/end markers are missing or episodes are truncated"],
        ["Camera quality", "Sample frames from both views", "View is blocked, misoriented or frozen"],
        ["State/action quality", "Ranges and action-to-state review", "Signals are constant, out of range or inconsistent with video"],
        ["Train/validation split", "Episode IDs and dataset version", "Frames from an episode leak across splits"],
    ], [34*mm, 67*mm, 71*mm]))
    section("Reproducible data record", "Save the validator report, dataset link or version, schema, episode IDs, split rule and a checksum manifest beside the dataset. Training should use a frozen version so the selected checkpoint can be tied to the exact data used.")
    story.extend([p("Final dataset statistics and validator outputs are pending. No final dataset size or quality score is claimed in this report.", "Callout"), PageBreak()])

    # 6. Step 5
    heading("Step 5 | Train, compare and select a policy", "Record the run so the result can be reproduced")
    section("Training procedure", "Select the workstation entry point that matches the dataset schema and intended deployment path. Record the exact command, code revision, environment, seed, input data version, training/validation split, model settings, compute hardware and run duration. Preserve complete logs and checkpoints; do not select a model from training loss alone.")
    section("Checkpoint selection", "Compare candidates on held-out episodes using predeclared measures such as command accuracy, per-class precision/recall, confusion matrix and sequence-level consistency where they apply to the selected policy. Record the checkpoint identifier and why it was chosen. These offline measures screen candidates; they do not replace the physical stair trial criteria on pages 2 and 8.")
    story.append(table([
        ["Run field", "Required record"],
        ["Data", "Dataset version, episode IDs, split method and validator output"],
        ["Environment", "OS, Python, packages, CPU/GPU and runtime versions"],
        ["Training", "Entry point, exact command, configuration, seed and duration"],
        ["Selection", "Held-out metrics, comparison rule and selected checkpoint hash"],
        ["Deployment package", "Exported model, matching metadata and file hashes"],
    ], [39*mm, 133*mm]))
    section("Current evidence", "The interim presentation indicates training was underway but does not include a final training log, selected checkpoint, held-out metrics or checkpoint hash. These fields must be completed from the training record before making a final performance claim.")
    story.extend([p("Do not infer physical success from training progress or offline accuracy. The ten-trial physical evaluation is reported separately.", "Callout"), PageBreak()])

    # 7. Step 6
    heading("Step 6 | Deploy and evaluate on the robot", "Observation first; then a controlled, supervised test")
    section("Deployment sequence", "1) Check model and matching metadata. 2) Stop conflicting robot services or serial readers according to the manual. 3) Launch observation-only mode. 4) Confirm both views, live state, predictions and confidence. 5) Clear the route, position the spotter and verify the hardware stop. 6) Run the approved command with the documented limits. 7) Stop, reset and log the outcome after every trial.")
    section("Source-level safeguards", "The current command deployment code defaults to observation-only. Its execution path requires an explicit flag, uses a confidence gate, requires three consecutive matching predictions, limits actions, applies a cooldown and asks the operator to confirm each action. The exact deployed revision and parameters must be checked on the robot before testing.")
    section("Stop conditions", "Stop immediately on a fall or near-fall, unexpected movement, lost camera or sensor stream, unknown action, person entering the route, unstable foot placement or hardware fault. Use the confirmed hardware stop for emergencies. Record any human assistance as an intervention and count the run as failed under the stated success rule.")
    section("Per-trial log", "For every attempt capture trial ID, date/time, operator, spotter, robot/model version, course setup, start pose, direction, start/end time, finish reached, timeout, fall, intervention, stop event and failure stage. Preserve video and console output where available.")
    story.append(table([
        ["Stage", "Evidence / decision"],
        ["Pre-run", "Safety checklist complete; model and robot versions recorded"],
        ["Run", "Start cue, elapsed time, progress stage and any stop event"],
        ["Outcome", "Pass/fail under the fixed rule; fall/intervention/failure stage"],
        ["Reset", "Robot inspected and returned to documented start state"],
    ], [33*mm, 139*mm]))
    story.append(PageBreak())

    # 8. Evaluation criteria/results
    heading("Policy evaluation | Criteria and aggregate measures", "Criteria transcribed from the interim presentation; outcomes await the trial log")
    story.append(table([
        ["Measure", "Criterion / definition", "Current result"],
        ["Trial count", "10 planned physical trials on the fixed course", "Pending"],
        ["Timeout", "45 s maximum per trial", "Pending"],
        ["Trial success", "Reach finish within 45 s without fall or human recovery / physical intervention", "Pending"],
        ["Policy target", "At least 8 successful trials out of 10 (>=80%)", "Proposed target; not measured"],
        ["Safety events", "Falls, emergency stops and human interventions, reported separately", "Pending"],
        ["Efficiency", "Completion time for successful runs; report median and range", "Pending"],
        ["Robustness", "Failure stage and outcome consistency across repeated runs", "Pending"],
    ], [30*mm, 94*mm, 48*mm]))
    section("Aggregate reporting", "Completion rate = successful trials / valid trials x 100. Report the numerator and denominator with the rate, not the percentage alone. Report median and range of completion times for successful trials. Report total falls, total interventions, timeout count and the stage where each failure occurred. Keep invalid setup runs distinct from policy failures and explain any repeat.")
    section("Decision rule", "The policy meets the slide's proposed primary target only if at least 8 of the 10 planned trials pass. Meeting the pass count does not erase falls or interventions; show those safety outcomes alongside completion. Any change to the course, start pose, policy version or safety settings must be documented before comparing results.")
    story.extend([p("No physical policy trial sheet or final run log was included in the files available for this report. Therefore all policy outcome values remain pending; the pilot capture is not a policy evaluation result.", "Callout"), PageBreak()])

    # 9. Trial table worksheet
    heading("Results | Ten-trial record", "Complete from the signed or time-stamped physical trial sheet")
    rows = [["Trial", "Pass", "Time (s)", "Fall", "Intervention", "Failure stage / notes"]]
    for i in range(1, 11):
        rows.append([str(i), "____", "______", "____", "________", "________________________"])
    story.append(table(rows, [13*mm, 19*mm, 24*mm, 17*mm, 27*mm, 72*mm], font="Tinyx"))
    story.extend([Spacer(1, 4*mm), p("Aggregate summary", "H2x")])
    story.append(table([
        ["Successful", "Falls", "Interventions", "Timeouts", "Median pass time", "Target met?"],
        ["___ / 10", "___", "___", "___", "___ s", "Yes / No"],
    ], [26*mm, 20*mm, 28*mm, 23*mm, 38*mm, 37*mm]))
    section("How to finalize this page", "Use one row per planned run. Mark pass only when the finish and time rule are both satisfied and no fall or intervention occurred. A timeout, fall or intervention is a failure, even if the robot later completes the course. Record the stage and short reason for each failure. Add the evaluation date, robot/model version and responsible operator to the final signed trial sheet.")
    story.extend([p("Results status at report preparation: the table is intentionally blank because the physical trial outcomes have not been provided.", "Callout"), PageBreak()])

    # 10. Contributions and reproducibility
    heading("Contributions, reproducibility and remaining evidence", "Replace role labels and pending fields with final project records")
    story.append(table([
        ["Member label", "Contribution recorded in interim slide", "Confirmation needed"],
        ["THACH", "Policy and experiment plan; training/deployment code; tuning and checkpoint selection", "Full name and final ownership"],
        ["DUC", "Robot, stair rig and sensors; demonstrations; synchronization; recorder/deployment support", "Full name and trial role"],
        ["LE", "Data consolidation/validation; model and deployment support; slides and documentation", "Full name and final ownership"],
    ], [24*mm, 98*mm, 50*mm]))
    section("Reproducibility package", "Source and README are in the project repository. Complete the dataset link/version, training logs, selected checkpoint and hash, exact run configuration, software versions, deployment command, robot firmware/calibration, trial log and demo-video link. Keep the exported model paired with its metadata and preserve a copy of the final trial sheet.")
    section("Known limitations", "The available materials document one pilot episode and a proposed evaluation protocol, not the final data volume or physical test outcomes. The platform description and logged servo channel count differ (17 DOF versus 16 channels) and require reconciliation. Full names, exact course dimensions, reset details and final safety controls also need confirmation.")
    section("Artifacts", "Final report PDF; project presentation; Ubuntu and robot operation manual; source/configuration and README. Dataset, training logs and checkpoint are expected later. The demo video is present in the local project folder and will be linked from the repository when its upload is complete.")
    section("Finalization checklist", "Insert the dataset and training evidence; calculate trial metrics from the ten-run sheet; resolve the channel-count discrepancy; confirm contributors' names and roles; check that the report, slides and repository agree; then replace this evidence-limited copy with the final submission version.")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return OUT


if __name__ == "__main__":
    print(build_pdf())

