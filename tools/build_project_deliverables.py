"""Build the TonyPi report and presentation files from the verified project notes."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether)
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
NAVY = "10253F"
BLUE = "2678B8"
CYAN = "50C5D8"
PALE = "EAF3F8"
INK = "213447"
MUTED = "5B6B7B"
ORANGE = "E59C42"


def footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(colors.HexColor("#D9E3EA"))
    canvas.line(18*mm, 15*mm, w-18*mm, 15*mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#647585"))
    canvas.drawString(18*mm, 10*mm, "TonyPi stair task | Working report — evidence-limited draft")
    canvas.drawRightString(w-18*mm, 10*mm, f"{doc.page}")
    canvas.restoreState()


def build_pdf():
    out = DOCS / "final_report.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=colors.HexColor("#10253F"), alignment=TA_LEFT, spaceAfter=9))
    styles.add(ParagraphStyle(name="Deck", parent=styles["Normal"], fontSize=12, leading=18, textColor=colors.HexColor("#526678"), spaceAfter=9))
    styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#10253F"), spaceBefore=6, spaceAfter=8))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=colors.HexColor("#2678B8"), spaceBefore=5, spaceAfter=4))
    styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontSize=9.2, leading=13.4, textColor=colors.HexColor("#213447"), spaceAfter=5))
    styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=8, leading=10.5, textColor=colors.HexColor("#526678")))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=9, leading=13, textColor=colors.HexColor("#213447"), backColor=colors.HexColor("#EAF3F8"), borderPadding=8, spaceBefore=4, spaceAfter=8))
    doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=19*mm, leftMargin=19*mm, topMargin=18*mm, bottomMargin=21*mm, title="TonyPi Stair Task — Final Report")
    S=[]
    S += [Spacer(1, 18*mm), Paragraph("TONYPI PRO", styles["Smallx"]), Paragraph("Learning a stair-climbing policy", styles["CoverTitle"]), Paragraph("Project report | Working draft for final evidence insertion", styles["Deck"]), Spacer(1, 5*mm)]
    cover = Table([[Paragraph("TASK", styles["Smallx"]), Paragraph("Train and deploy a learned control policy for the robot to approach, climb, cross the landing and descend a stair structure.", styles["Bodyx"])], [Paragraph("PLATFORM", styles["Smallx"]), Paragraph("TonyPi Pro; Raspberry Pi 5; head and leg cameras; IMU; bus servos.", styles["Bodyx"])], [Paragraph("EVIDENCE STATUS", styles["Smallx"]), Paragraph("Project proposal and week-two report reviewed. Final dataset, selected checkpoint and quantitative policy evaluation are not yet present in this workspace.", styles["Bodyx"]) ]], colWidths=[34*mm, 128*mm])
    cover.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#EAF3F8")),("VALIGN",(0,0),(-1,-1),"TOP"),("BOX",(0,0),(-1,-1),0.5,colors.HexColor("#D9E3EA")),("INNERGRID",(0,0),(-1,-1),0.4,colors.HexColor("#D9E3EA")),("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),9),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
    S += [cover, Spacer(1, 10*mm), Paragraph("Report map", styles["H2x"]), Paragraph("Task definition · six project steps · results · individual contributions · reproducibility and remaining evidence", styles["Bodyx"]), PageBreak()]

    def heading(title, subtitle=None):
        S.append(Paragraph(title, styles["H1x"]))
        if subtitle: S.append(Paragraph(subtitle, styles["Bodyx"]))
    def step(title, body):
        S.append(Paragraph(title, styles["H2x"]))
        S.append(Paragraph(body, styles["Bodyx"]))
    heading("Task definition", "Project scope and success criteria")
    S += [Paragraph("Objective", styles["H2x"]), Paragraph("Develop a data-driven policy that lets TonyPi Pro traverse a stair task using synchronized visual and proprioceptive observations, then assess it on the physical robot.", styles["Bodyx"]), Paragraph("Operational task", styles["H2x"]), Paragraph("Start at a marked position on level ground; approach the first riser; climb to the landing; cross it; descend; and stop at the marked finish. A trial is counted as completed only if the robot reaches the finish without falling or requiring a human recovery.", styles["Bodyx"]), Paragraph("Observations and actions", styles["H2x"]), Paragraph("The project materials describe two camera views, measured servo positions and six-axis IMU readings. The recorded action representation and final deployment pathway must be confirmed against the final dataset and selected checkpoint before this section is frozen.", styles["Bodyx"]), Paragraph("Evaluation protocol", styles["H2x"]), Paragraph("The week-two deck proposes ten trials, a 45-second timeout and a pass threshold of eight successful trials. These are proposed criteria, not verified final results. Record the actual protocol and report completion rate, falls, time, intervention and failure stage.", styles["Callout"]), PageBreak()]

    heading("Six project steps", "The working structure below follows the available project materials; replace it if the course rubric specifies a different sequence.")
    step("1 · Define the task", "Specify the stair geometry, start and finish markers, task direction, reset conditions and trial success criteria. Record stair dimensions and the allowed assistance policy: [INSERT VERIFIED VALUES].")
    step("2 · Prepare the platform", "Configure the TonyPi Pro, Raspberry Pi 5, cameras, IMU, servo bus and stair rig. Confirm camera identity, sensor availability, robot stance and a safe physical stop procedure before recording or deployment.")
    step("3 · Collect demonstrations", "Use joystick teleoperation to demonstrate approach, ascent, landing traversal and descent. The source materials describe two cameras, servo state, IMU and command labels. The week-two report documents a 669-frame, 44.5-second episode at 15 fps; it does not establish the final dataset size.")
    step("4 · Validate and prepare data", "Check frame alignment, timestamps, episode boundaries, missing values, camera views, sensor ranges and action-to-state tracking. The week-two report describes signal plots and a working recording path; final dataset validation and sample count remain to be inserted.")
    step("5 · Train and select a policy", "Train on the approved demonstration split, preserve the configuration and logs, compare candidate checkpoints on held-out episodes, and select one checkpoint using a documented metric. Add final model type, settings, compute, training duration and checkpoint identifier here: [PENDING SOURCE/LOGS].")
    step("6 · Deploy and evaluate", "Begin in observation-only mode, then run a supervised physical trial after the safety checklist passes. Evaluate both stair directions if in scope. Enter trial-level outcomes and aggregate metrics only after the run log is available.")
    S += [Spacer(1,3*mm), Paragraph("Evidence boundary", styles["H2x"]), Paragraph("Planning targets, one-episode recorder evidence and final policy performance are different evidence levels. This report keeps them separate; no final success rate is claimed without trial records.", styles["Callout"]), PageBreak()]

    heading("Results", "What the reviewed material supports today")
    rows=[["Evidence item","Reported value","Status"],["Pilot capture","669 frames; 44.5 s; 15 fps; two camera views","Reported in week-two deck"],["Sensors","16 servo positions and six IMU axes in week-two specification","Confirm against final data"],["Pilot demonstrations","One episode shown in recorder evidence","Not the final dataset count"],["Training","Training had started; no final selected checkpoint or metrics provided","Pending logs/checkpoint"],["Physical policy trials","10 trials / 45 s timeout / 8 of 10 pass proposed","Protocol target only; outcomes pending"]]
    t=Table([[Paragraph(str(c),styles["Smallx"]) for c in row] for row in rows],colWidths=[35*mm,81*mm,46*mm],repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#10253F")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#D9E3EA")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8FA")]),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
    S += [t, Spacer(1,5*mm), Paragraph("Final result summary",styles["H2x"]), Paragraph("Completion: [N/N] · falls: [N] · human interventions: [N] · median completion time: [s] · checkpoint: [identifier] · evaluation date: [date]. Attach the trial table and failure notes when the evaluation log is provided.",styles["Callout"]), Paragraph("Limitations",styles["H2x"]), Paragraph("The current evidence packet is an interim report and proposal, not a complete final experiment record. Final dataset statistics, reproducible training configuration, selected checkpoint, held-out evaluation and full names/roles require source materials or team confirmation.",styles["Bodyx"]), PageBreak()]

    heading("Individual contributions", "Names and role allocation transcribed from the week-two report; confirm full names and actual work before submission.")
    rows=[["Member label","Contribution recorded in the project slide","Output"],["THACH","Define policy and experiment plan; implement training/deployment code; train, tune and select the checkpoint.","Policy and training report"],["DUC","Set up robot, cameras, IMU, servos and stair rig; collect and label demonstrations; check synchronization; contribute recorder/deployment work.","Working robot and raw data"],["LE","Consolidate and format data; build validation tools; support model code and deployment; prepare slides and documentation.","Training-ready data and deployment"]]
    t=Table([[Paragraph(str(c),styles["Smallx"]) for c in row] for row in rows],colWidths=[28*mm,99*mm,35*mm],repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#10253F")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#D9E3EA")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8FA")]),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
    S += [t, Spacer(1,5*mm), Paragraph("Contribution statement",styles["H2x"]), Paragraph("[Replace each label with the member's preferred full name. Confirm individual ownership, shared tasks, and who performed final physical trials. Add any additional contributors and acknowledgements.]",styles["Bodyx"]), PageBreak()]

    heading("Reproducibility and deliverables")
    S += [Paragraph("Repository layout",styles["H2x"]), Paragraph("Source scripts are organized under pc/ for workstation workflows, pi/ for robot-side workflows, new_policy/ for the newer history-based experiment and tools/ for analysis utilities. The uploaded code bundle explicitly states that the dataset is not included.",styles["Bodyx"]), Paragraph("Reproduction record to complete",styles["H2x"]), Paragraph("Python and package versions: [PENDING] · operating systems: [PENDING] · dataset link/version: [PENDING] · exact training command and configuration: [PENDING] · random seed: [PENDING] · checkpoint path and hash: [PENDING] · deployment command: [PENDING] · robot firmware and calibration: [PENDING].",styles["Callout"]), Paragraph("Artifacts",styles["H2x"]), Paragraph("Dataset: [ADD LINK / LOCATION] · Training logs and checkpoints: [ADD REPOSITORY PATH] · Demo video: demo_tonyPI.mp4 · Source code: tonypi_code/ · This report: docs/final_report.pdf · Slides: docs/project_presentation.pptx · Operation Manual: docs/operation_manual.pptx.",styles["Bodyx"]), Paragraph("Source material",styles["H2x"]), Paragraph("Interim project proposal and week-two progress presentation supplied in the project folder. These are planning and progress materials. Replace this note with stable repository references in the submission copy.",styles["Smallx"]), Spacer(1,5*mm), Paragraph("Finalization checklist",styles["H2x"]), Paragraph("Insert final dataset and training evidence; verify the trial-level results; confirm member names and contribution statements; confirm robot stop controls and deployment settings; replace each [PENDING] field; ensure slide and report statements agree.",styles["Bodyx"])]
    doc.build(S, onFirstPage=footer, onLaterPages=footer)


def add_bg(slide, color=NAVY):
    shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(7.5))
    shape.fill.solid(); shape.fill.fore_color.rgb=RGBColor.from_string(color); shape.line.fill.background()
    slide.shapes._spTree.remove(shape._element); slide.shapes._spTree.insert(2,shape._element)

def textbox(slide,x,y,w,h,text,size=18,color=INK,bold=False,font="Aptos",align=PP_ALIGN.LEFT):
    box=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=box.text_frame; tf.clear(); tf.word_wrap=True
    tf.margin_left=Inches(.03); tf.margin_right=Inches(.03); tf.margin_top=Inches(.02); tf.margin_bottom=Inches(.02)
    p=tf.paragraphs[0]; p.text=text; p.alignment=align
    p.font.name=font; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=RGBColor.from_string(color)
    return box

def base_slide(prs,title,kicker="TONYPI PRO · STAIR TASK"):
    s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=RGBColor(248,251,253)
    bar=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(.14)); bar.fill.solid(); bar.fill.fore_color.rgb=RGBColor.from_string(BLUE); bar.line.fill.background()
    textbox(s,.65,.38,12,.25,kicker,9,BLUE,True)
    textbox(s,.65,.76,12, .6,title,27,NAVY,True)
    textbox(s,.65,7.14,11,.2,"TonyPi Pro · Project working draft",8,MUTED)
    return s

def card(slide,x,y,w,h,title,body,accent=BLUE):
    sh=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=RGBColor(255,255,255); sh.line.color.rgb=RGBColor(220,230,236)
    textbox(slide,x+.18,y+.15,w-.36,.35,title,14,accent,True)
    textbox(slide,x+.18,y+.58,w-.36,h-.7,body,12,INK)

def bullet_lines(lines): return "\n".join("•  "+x for x in lines)

def build_project_deck():
    p=Presentation(); p.slide_width=Inches(13.333); p.slide_height=Inches(7.5)
    s=p.slides.add_slide(p.slide_layouts[6]); add_bg(s)
    textbox(s,.85,.75,11,.3,"TONYPI PRO  /  PROJECT REPORT",12,CYAN,True)
    textbox(s,.85,1.55,10.8,1.5,"Learning to climb\nstairs",38,"FFFFFF",True)
    textbox(s,.88,3.55,9.7,.85,"From joystick demonstrations to supervised robot evaluation",19,"D7E6F0")
    for i,(n,t) in enumerate([("01","DEFINE"),("02","COLLECT"),("03","VALIDATE"),("04","TRAIN"),("05","DEPLOY"),("06","EVALUATE")]):
        x=.9+i*2.02
        textbox(s,x,5.65,.45,.3,n,11,CYAN,True); textbox(s,x,6.02,1.85,.35,t,11,"FFFFFF",True)
    textbox(s,.9,7.08,10,.2,"Working draft · evidence and metrics placeholders are labeled",8,"B6C7D4")

    s=base_slide(p,"Task definition")
    card(s,.7,1.75,3.8,2.1,"Goal","Approach the stair structure, climb to the landing, cross, descend and stop at the marked finish.")
    card(s,4.75,1.75,3.8,2.1,"Robot inputs","Two camera views, measured servo positions and six-axis IMU are described in the project materials.",CYAN)
    card(s,8.8,1.75,3.8,2.1,"Success","Reach finish without a fall or human recovery. Confirm exact stair geometry and trial protocol.",ORANGE)
    textbox(s,.9,4.55,11.5,.8,"Evaluation target in week-two plan: 10 trials · 45 s timeout · ≥8 successful runs. This is a proposed criterion; actual outcomes are pending.",17,NAVY,True)
    textbox(s,.9,5.75,11.3,.55,"Task definition to freeze: [stair dimensions] · [start/finish markers] · [reset procedure] · [direction(s) included]",13,MUTED)

    steps=[("01 · DEFINE","Task, course and pass criteria"),("02 · PREPARE","Robot, sensors, rig and safety"),("03 · COLLECT","Joystick demonstrations"),("04 · VALIDATE","Timing, quality and schema"),("05 · TRAIN","Compare runs and select checkpoint"),("06 · DEPLOY","Supervised trials and analysis")]
    s=base_slide(p,"Six-step project workflow")
    for i,(t,b) in enumerate(steps):
        x=.85+(i%3)*4.15; y=1.85+(i//3)*2.25
        card(s,x,y,3.75,1.65,t,b,[BLUE,CYAN,ORANGE][i%3])

    s=base_slide(p,"Platform and sensing")
    card(s,.75,1.75,3.8,2.0,"Robot","TonyPi Pro\nRaspberry Pi 5\nBus-servo humanoid",BLUE)
    card(s,4.75,1.75,3.8,2.0,"Vision","Head camera: forward scene\nLeg camera: tread / foot region",CYAN)
    card(s,8.75,1.75,3.8,2.0,"State","Servo positions\nIMU: acceleration + gyroscope\nExact channel count: verify final dataset",ORANGE)
    textbox(s,.9,4.55,11.3,.7,"The proposal describes 17 DOF; the week-two data specification describes 16 recorded servo channels. Confirm the final platform and recorded channel count before freezing the report.",15,NAVY,True)
    architecture_slide(p,"System architecture and data flow")

    s=base_slide(p,"Demonstration collection")
    card(s,.75,1.8,3.8,2.0,"Operator","Teleoperate approach, ascent, landing traversal and descent; reset consistently between episodes.")
    card(s,4.75,1.8,3.8,2.0,"Recorder","Two camera streams + robot state + IMU + command labels; timestamp each frame and action.",CYAN)
    card(s,8.75,1.8,3.8,2.0,"Pilot evidence","One episode shown: 669 frames · 44.5 s · 15 fps. Final dataset count is not provided.",ORANGE)
    textbox(s,.9,4.65,11.2,.6,"Dataset link / repository path: [ADD AFTER DATA UPLOAD]",15,BLUE,True)

    s=base_slide(p,"Validation before training")
    for i,(a,b) in enumerate([("Synchronization","Frames and sensor/action timestamps align"),("Completeness","No missing frames, labels or episode boundaries"),("Signal quality","Camera views clear; sensor ranges plausible"),("Action tracking","Measured joints respond consistently to commands")]):
        card(s,.8+(i%2)*6.0,1.7+(i//2)*2.0,5.55,1.55,a,b,[BLUE,CYAN,ORANGE,BLUE][i])
    textbox(s,.95,6.0,11,.4,"Validation report, dataset version and exact counts: [PENDING]",14,MUTED)

    s=base_slide(p,"Training and checkpoint selection")
    card(s,.75,1.8,3.8,2.3,"Training record","Dataset version: [ ]\nConfiguration: [ ]\nSeed / hardware / duration: [ ]")
    card(s,4.75,1.8,3.8,2.3,"Selection rule","Held-out episodes and predeclared metric: [ ]\nSelected checkpoint: [ ]",CYAN)
    card(s,8.75,1.8,3.8,2.3,"Evidence","Training curves: [attach]\nValidation metrics: [attach]\nLogs / checkpoint link: [ ]",ORANGE)
    textbox(s,.95,5.0,11,.5,"Only final, verified configuration and results should replace the placeholders.",14,NAVY,True)

    s=base_slide(p,"Deployment and evaluation")
    card(s,.8,1.75,3.7,2.1,"1 · Safe start","Observation-only mode → verify cameras, state and model output before allowing motion.")
    card(s,4.8,1.75,3.7,2.1,"2 · Supervised run","Clear the area; spotter at the robot; test with low action limit and known stop control.",CYAN)
    card(s,8.8,1.75,3.7,2.1,"3 · Log every trial","Success / fall / intervention / time / failure stage / policy version.",ORANGE)
    textbox(s,.95,4.65,11.2,.8,"Results: completion [ ] / [ ] · falls [ ] · interventions [ ] · median time [ ] s · evaluation date [ ]",17,NAVY,True)

    s=base_slide(p,"Results: confirmed versus pending")
    card(s,.8,1.75,5.55,2.5,"Reported in interim materials","• Pilot capture: 669 frames, 44.5 s at 15 fps\n• Two camera views\n• Recording and signal plots reviewed",BLUE)
    card(s,6.95,1.75,5.55,2.5,"Awaiting final evidence","• Dataset size and version\n• Training curves and checkpoint\n• Physical trial outcomes\n• Final success rate and timing",ORANGE)
    textbox(s,.95,4.9,11.4,.9,"No final policy performance is claimed until the logs and trial sheet are supplied.",17,NAVY,True)

    s=base_slide(p,"Team contributions")
    card(s,.75,1.75,3.8,2.6,"THACH","Policy and experiment plan; training/deployment code; tuning and checkpoint selection.")
    card(s,4.75,1.75,3.8,2.6,"DUC","Robot and stair rig; sensors; demonstrations; synchronization; recorder/deployment support.",CYAN)
    card(s,8.75,1.75,3.8,2.6,"LE","Data consolidation and validation; model/deployment support; slides and documentation.",ORANGE)
    textbox(s,.9,5.2,11.5,.55,"Labels and responsibilities transcribed from the interim slide. Replace with full names and confirm ownership.",13,MUTED)

    s=base_slide(p,"Limitations and next actions")
    items=["Add dataset and versioned split","Add exact training configuration and selected checkpoint","Run and tabulate physical policy trials","Resolve recorded actuator count against platform description","Confirm member names, safety controls and final six-step rubric"]
    textbox(s,1.0,1.75,11.5,3.9,bullet_lines(items),19,INK)
    textbox(s,1.0,6.1,11,.35,"Final claim boundary: distinguish plan, pilot capture and completed evaluation.",14,BLUE,True)

    s=base_slide(p,"Reproducibility and artifacts")
    card(s,.75,1.75,3.8,2.5,"Source","tonypi_code/\nREADME and reproduction steps\nDataset not present in upload",BLUE)
    card(s,4.75,1.75,3.8,2.5,"Training evidence","Logs: [link]\nCheckpoint: [link]\nDataset: [link]",CYAN)
    card(s,8.75,1.75,3.8,2.5,"Submission","Final report PDF\nThis presentation\nOperation Manual\nDemo video",ORANGE)
    textbox(s,.9,5.2,11.6,.65,"Project folder: https://github.com/[OWNER]/[REPOSITORY] · replace after repository is selected",13,MUTED)
    p.save(DOCS/"project_presentation.pptx")


def add_manual_slide(p,title,subtitle,body,tag="OPERATION MANUAL"):
    s=base_slide(p,title,tag)
    textbox(s,.75,1.48,11.8,.4,subtitle,13,BLUE,True)
    textbox(s,.85,2.05,11.5,4.5,body,17,INK)
    return s

def code_panel(slide,x,y,w,h,code,size=12):
    sh=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=RGBColor.from_string(NAVY); sh.line.fill.background()
    textbox(slide,x+.18,y+.12,w-.36,h-.2,code,size,"FFFFFF",False,"Consolas")

def architecture_slide(prs,title="Hardware and software connection"):
    s=base_slide(prs,title)
    card(s,.55,1.72,3.05,1.0,"Head camera","USB 0:2 · V4L2",BLUE)
    card(s,.55,2.98,3.05,1.0,"Leg camera","USB 0:1 · V4L2",BLUE)
    card(s,.55,4.24,3.05,1.0,"Servos + IMU","Hiwonder controller board",ORANGE)
    card(s,4.28,2.62,3.25,2.05,"Raspberry Pi 5","Ubuntu / Python\nOpenCV + recorder/deployer\nBoard SDK via /dev/ttyAMA0",CYAN)
    card(s,8.55,1.72,4.0,1.2,"Training workstation","Validate data → train policy → export model + JSON",BLUE)
    card(s,8.55,3.25,4.0,1.2,"Dataset + model","Parquet + MP4 episodes\nONNX model + matching JSON",ORANGE)
    card(s,8.55,4.82,4.0,1.15,"Operator laptop","Same Wi-Fi/LAN\nLive viewer on port 8080",CYAN)
    def line(x1,y1,x2,y2,label):
        ln=s.shapes.add_connector(1,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
        ln.line.color.rgb=RGBColor.from_string(BLUE); ln.line.width=Pt(2)
        textbox(s,min(x1,x2),min(y1,y2)-.22,abs(x2-x1),.2,label,8,MUTED,True,align=PP_ALIGN.CENTER)
    line(3.6,2.22,4.28,3.08,"USB")
    line(3.6,3.48,4.28,3.62,"USB")
    line(3.6,4.74,4.28,4.18,"UART / SDK")
    line(8.55,2.25,7.53,3.08,"episode files")
    line(8.55,3.85,7.53,3.85,"model + JSON")
    line(8.55,5.35,7.53,4.42,"Wi-Fi / LAN")
    textbox(s,.7,6.3,11.8,.4,"Keep camera USB ports fixed. Verify /dev/v4l/by-path before recording; use the viewer URL printed by the running script.",10,MUTED)
    return s

def build_manual():
    p=Presentation(); p.slide_width=Inches(13.333); p.slide_height=Inches(7.5)
    s=p.slides.add_slide(p.slide_layouts[6]); add_bg(s)
    textbox(s,.85,.75,11,.3,"TONYPI PRO  /  CONTROLLED ROBOT OPERATION",12,CYAN,True)
    textbox(s,.85,1.55,11,1.3,"Operation Manual",38,"FFFFFF",True)
    textbox(s,.88,3.2,10.7,.75,"Supervised stair-task policy deployment",20,"D7E6F0")
    textbox(s,.9,5.15,10.8,.75,"Working draft · confirm robot-specific emergency stop and environment before motion",13,"F5C77E")
    add_manual_slide(p,"Scope and operating boundary","Read this before connecting the robot","• Covers workstation preparation, robot-side checks, observation-only validation and supervised trials.\n• Follow the exact launch command and parameters from the deployed code/configuration.\n• This manual does not replace the robot manufacturer's safety instructions.\n• Do not enable motion until the stop method and spotter role are confirmed.")
    add_manual_slide(p,"Required equipment","Do not proceed if a required item is missing","• TonyPi Pro with Raspberry Pi 5 and charged power source\n• Head and leg cameras; IMU and servo bus available\n• Stable stair rig with clear landing and flat exit\n• Workstation with the chosen model, metadata and runtime\n• One operator and one spotter with direct access to the robot\n• Emergency stop method: [CONFIRM HARDWARE / SOFTWARE CONTROL]")
    add_manual_slide(p,"Prepare the test area","Keep the robot and people protected","• Secure the stair structure; remove loose items from the route.\n• Place mats or other approved fall protection around the rig.\n• Keep hands, cables and bystanders outside the robot's swept area.\n• Position the spotter beside the robot without standing in its path.\n• Agree on a verbal stop word and the physical stop control before power-on.\n• Do not test on an edge, table or unsupported platform.")
    add_manual_slide(p,"Inspect and power on","Use the project's approved startup order","1. Inspect fasteners, feet, cables, servo horns and stair stability.\n2. Check battery/power and ensure the robot is supported while inactive.\n3. Start robot services only as specified by the project setup.\n4. Confirm the camera views, IMU readings and servo state are updating.\n5. Ensure no teleoperation or competing service is controlling the robot.\n6. Record software version, model file and operator before a trial.")
    add_manual_slide(p,"Calibrate and verify sensors","Resolve these settings from the current configuration","• Confirm camera device mapping and image orientation.\n• Confirm both camera views are live and not occluded.\n• Verify servo IDs, measured positions and expected standing pose.\n• Check IMU axes and stationary baseline.\n• Confirm timestamps and frame rate match the model preprocessing.\n• Calibration file/version: [INSERT] · expected ranges: [INSERT].")
    add_manual_slide(p,"Load model in observation-only mode","Start without permitting robot motion","• Load the approved model and its matching metadata file.\n• Confirm model file hash/version: [INSERT].\n• Use deployment's default non-execution mode first. The current source implements observation-only behavior unless the explicit execution flag is supplied.\n• Verify camera inputs, output labels/confidences and preview stream.\n• If views freeze, confidence is unstable, or a sensor is missing: stop and do not proceed.")
    add_manual_slide(p,"Pre-run checklist","Operator reads each item aloud","□ Route and stair rig are secure; people clear.\n□ Spotter is in position; stop word and stop control tested.\n□ Robot begins from the documented start pose and location.\n□ Cameras, IMU and servo measurements are live.\n□ Correct model and metadata are loaded.\n□ Execution limits, allowlist and confidence threshold are reviewed.\n□ Trial log is open and policy version is recorded.")
    add_manual_slide(p,"Enable one supervised run","The code includes explicit operator gates","• Current deployment code requires an explicit execution option before commands are sent.\n• It checks for conflicting robot/joystick services before execution.\n• An action is proposed only after repeated matching predictions and the configured confidence gate.\n• Each action requires operator confirmation; skip and quit inputs are available.\n• The current code defaults to at most five actions with a two-second cooldown. Confirm these values in the exact deployed file before use.")
    add_manual_slide(p,"Monitor the robot","Keep the stop control within reach","Watch for loss of balance, unexpected turn, foot slip, command repetition, camera freeze, abnormal servo motion, cable snag or a person entering the area. Stop immediately if behavior differs from the approved route. Do not reach into moving joints. Do not attempt to catch the robot by placing hands under its body.")
    add_manual_slide(p,"Stop and recover","Stop before investigating","• Use the confirmed physical/software stop control; do not rely on the model to stop itself.\n• The current source handles Ctrl+C by stopping the active action group and returning to a stand pose; verify this behavior on the exact deployed version and keep the spotter ready.\n• If the robot falls or a servo binds, disconnect power only using the approved procedure.\n• Clear the route, inspect the robot and record the event before another run.\n• Stop method details and safe recovery pose: [CONFIRM WITH ROBOT OWNER].")
    add_manual_slide(p,"Trial recording and reset","One row per attempt","Record: trial ID, date/time, operator, spotter, model hash, start pose, stair setup, direction, actions taken, completion, elapsed time, fall, intervention, stop event and failure stage. After each trial, return the robot to a safe supported state, inspect it, reset the scene, and wait for the authorized operator to begin the next attempt.")
    add_manual_slide(p,"Troubleshooting","Do not bypass safety gates to clear a fault","No camera → check device mapping and USB connection, then restart the viewer.\nNo model output → verify model/metadata pair and runtime input names.\nUnexpected command → stay in observation-only mode and inspect inputs/logs.\nConflicting service → stop the conflicting service only using the documented procedure.\nRobot drifts or slips → stop, inspect surface/feet and recalibrate before retry.\nRepeated fault or unknown state → power down safely and contact the project owner.")
    add_manual_slide(p,"Shutdown and file handling","Leave the robot and data in a known state","• Stop the policy with the approved control and verify the robot is stationary.\n• Stop any test viewer or project service not required for normal idle operation.\n• Power down following the robot's approved procedure; support the robot while unpowered.\n• Save logs with trial IDs; back up raw data and avoid overwriting source episodes.\n• Record faults and changes to calibration, model or configuration.")
    add_manual_slide(p,"Release checklist","Complete before sharing this manual as final","□ Confirm physical emergency stop and recovery pose.\n□ Confirm exact deployment command and model path.\n□ Recheck allowed actions, confidence gate and run limits.\n□ Confirm calibration, camera mapping and sensor ranges.\n□ Add maintainer contact, firmware/runtime versions and date.\n□ Replace every [CONFIRM] and [INSERT] field using approved project documentation.")
    p.save(DOCS/"operation_manual.pptx")


def build_manual_ubuntu():
    p=Presentation(); p.slide_width=Inches(13.333); p.slide_height=Inches(7.5)
    s=p.slides.add_slide(p.slide_layouts[6]); add_bg(s)
    textbox(s,.85,.75,11,.3,"TONYPI PRO  /  UBUNTU SETUP + ROBOT OPERATION",12,CYAN,True)
    textbox(s,.85,1.55,11,1.3,"Operation Manual",38,"FFFFFF",True)
    textbox(s,.88,3.2,11,.75,"Ubuntu packages · Python commands · hardware/software connections",18,"D7E6F0")
    textbox(s,.9,5.15,11,.75,"Draft · confirm the exact Ubuntu image and stop method before enabling motion",13,"F5C77E")

    add_manual_slide(p,"1 · Scope and prerequisites","Run Pi setup commands on the Raspberry Pi 5","• Covers Ubuntu package setup, source checkout, hardware/software connections, recording, data validation and supervised deployment.\n• The source bundle does not include the dataset, selected model, sidecar metadata JSON or a pinned dependency lockfile.\n• Obtain the approved model and matching JSON before deployment.\n• Complete install and observation-only checks before physical movement.")
    architecture_slide(p,"2 · Hardware and software connection")
    add_manual_slide(p,"3 · Connect the hardware","Power down before inserting or moving cables","• Head camera → Pi USB port mapped as `usb-0:2`; configured path ends `usb-0:2:1.0-video-index0`.\n• Leg camera → Pi USB port mapped as `usb-0:1`; configured path ends `usb-0:1:1.0-video-index0`. Keep the cameras in their mapped ports, or update the camera map.\n• Servo bus + IMU → Hiwonder robot-controller board. The Pi code reads both through the board SDK/serial link and warns if another process reads `/dev/ttyAMA0`.\n• Follow the TonyPi Pro wiring guide for exact harness, pinout and power sequence; do not infer battery wiring from this diagram.")
    add_manual_slide(p,"4 · Connect the operator laptop","Use the robot access point or a shared LAN","• Connect the laptop to the same Wi-Fi/LAN as the Pi.\n• On the Pi, get its address with `hostname -I`.\n• The scripts start a live viewer on port 8080 by default and print the viewer URL. Open that printed address from the laptop.\n• The current code prints `http://192.168.149.1:8080`; use the printed URL because network setup can differ.\n• Optional SSH: `ssh <pi-user>@<pi-address>`. Never put passwords or tokens in shell commands or repository URLs.")

    s=base_slide(p,"5 · Install Ubuntu system packages","Ubuntu 64-bit ARM is expected for the Raspberry Pi 5")
    textbox(s,.85,1.52,11.5,.3,"Run these commands in a Pi terminal:",13,BLUE,True)
    code_panel(s,.8,2.0,11.75,2.3,"sudo apt update\nsudo apt install -y git python3 python3-venv python3-pip python3-dev \\\n  build-essential ffmpeg v4l-utils python3-opencv python3-numpy \\\n  python3-pandas python3-pygame",16)
    textbox(s,.85,4.65,11.4,.3,"Grant access to camera and serial devices, then reboot:",13,BLUE,True)
    code_panel(s,.8,5.05,11.75,1.25,"sudo usermod -aG video,dialout $USER\nsudo reboot",14)

    s=base_slide(p,"6 · Clone the project and create a Python environment")
    textbox(s,.85,1.53,11.5,.35,"After the private repository is populated, run on the Pi:",13,BLUE,True)
    code_panel(s,.8,1.98,11.75,2.3,"git clone https://github.com/duc042103/tonypi-stair-climbing.git \\\n  ~/tonypi-stair-climbing\ncd ~/tonypi-stair-climbing\npython3 -m venv --system-site-packages .venv\nsource .venv/bin/activate",14)
    textbox(s,.85,4.55,11.5,.3,"Install the Pi-side Python dependencies in that environment:",13,BLUE,True)
    code_panel(s,.8,4.98,11.75,1.55,"python -m pip install --upgrade pip\npython -m pip install -r requirements-pi.txt",14)
    textbox(s,.85,6.7,11.5,.24,"The Hiwonder SDK must already be present on the robot image; this repository does not contain it.",9,MUTED)

    s=base_slide(p,"7 · Verify Ubuntu, camera and SDK setup")
    code_panel(s,.8,1.65,11.75,2.35,"uname -m\npython --version\npython -c \"import cv2, numpy, pandas, pygame, pyarrow, onnxruntime; print('imports OK')\"\npython -c \"import hiwonder.ActionGroupControl; print('robot SDK OK')\"",12)
    code_panel(s,.8,4.45,11.75,1.25,"ls -l /dev/v4l/by-path/\nv4l2-ctl --list-devices",13)
    textbox(s,.85,6.0,11.5,.6,"If hiwonder is missing, restore the vendor SDK using the approved TonyPi Ubuntu image instructions. Do not install an unrelated replacement package.",12,MUTED)

    add_manual_slide(p,"8 · Camera and serial checks","Resolve mapping before recording","• The recorder maps cameras using stable `/dev/v4l/by-path` names, not a guessed `/dev/video0` order.\n• Current camera configuration: 640×480 YUYV at 15 fps; head view rotates 180° and leg view 270°.\n• Keep USB ports fixed. If a port changes, edit `pi/record_newformat.py` and re-check both views.\n• Only one process may read the board serial stream at a time. Stop conflicting robot/joystick services before recording or deployment.\n• Stop if servo state stays at 500 or IMU values stay zero; inspect board connection and serial ownership.")

    s=base_slide(p,"9 · Record demonstrations","Start from repository root; use the Pi venv")
    code_panel(s,.8,1.7,11.75,1.35,"sudo systemctl stop tonypi joystick\nsource .venv/bin/activate",14)
    code_panel(s,.8,3.3,11.75,1.3,"python pi/record_newformat.py \\\n  --root /home/pi/tonypi_lerobot/climb_stairs \\\n  --task \"climb the stairs\"",14)
    textbox(s,.85,4.9,11.5,1.4,"Controller cues in the script: START begins/stops and saves; SELECT cancels the active episode; X requests step-up; B requests step-down; L1 returns to stand. Use the live viewer to check both cameras and sensor plots. Press Ctrl+C to exit. Restore services only after no recorder/deployer process remains.",13,INK)

    s=base_slide(p,"10 · Validate each dataset before training")
    code_panel(s,.8,1.75,11.75,1.1,"python pc/tonypi_project/check_dataset.py \\\n  --root /path/to/climb_stairs",14)
    textbox(s,.85,3.2,11.5,2.5,"Review the summary and plots:\n• episode/frame counts and task labels\n• camera views and frame alignment\n• timestamps, sensor ranges and missing values\n• action-to-state tracking and video playback\n\nKeep the validation report beside the dataset version. Do not train on episodes with missing or misaligned streams.",15,INK)

    s=base_slide(p,"11 · Put the correct model on the Pi","The ONNX model and matching JSON are a pair")
    textbox(s,.85,1.65,11.4,1.0,"Copy the approved model and same-basename metadata to the Pi. Example paths:",14,INK)
    code_panel(s,.8,2.6,11.75,1.1,"/home/pi/cmd/cmd_tonypi.onnx\n/home/pi/cmd/cmd_tonypi.json",14)
    textbox(s,.85,4.0,11.4,1.4,"Verify the checkpoint/export hash and model metadata before running. The JSON supplies model input dimensions and output classes. CPU ONNX Runtime is supported on Linux ARM64; if `uname -m` shows 32-bit ARM, stop and use a compatible runtime build.",14,INK)

    s=base_slide(p,"12 · Run observation-only mode first","This command does not send motion commands")
    code_panel(s,.8,1.75,11.75,1.65,"sudo systemctl stop tonypi joystick\nsource .venv/bin/activate\npython pi/deploy_cmd.py \\\n  --model /home/pi/cmd/cmd_tonypi.onnx",14)
    textbox(s,.85,3.75,11.4,1.7,"Open the viewer URL printed in the terminal. Check camera orientation, live servo/IMU readings and predicted command/confidence while the robot is supported and the route is clear. Quit with `q` or Ctrl+C. Do not add `--execute` during this check.",14,INK)

    s=base_slide(p,"13 · Enable one supervised trial","Only after every pre-run check passes")
    code_panel(s,.8,1.72,11.75,1.1,"python pi/deploy_cmd.py \\\n  --model /home/pi/cmd/cmd_tonypi.onnx --execute",14)
    textbox(s,.85,3.1,11.4,2.4,"Current script defaults: confidence ≥0.6; three matching predictions; at most five actions; one-second prediction interval; two-second cooldown. Each action needs operator confirmation: Enter runs, `s` skips, `q` stops. Verify the exact deployed revision and parameter values. Keep a spotter beside the robot and the confirmed hardware stop within reach.",15,INK)

    add_manual_slide(p,"14 · Stop, recover and record trials","Stop first when the robot behaves unexpectedly","• Ctrl+C enters the script shutdown handler; execution mode attempts to stop the action group and command stand. Verify this behavior on the deployed build.\n• For an emergency, use the confirmed hardware stop; do not rely on the model or terminal as the only stop.\n• Record trial ID, date, model hash, start pose, direction, outcome, time, fall/intervention, failure stage and stop event.\n• Support and inspect the robot before reset or another run.")
    add_manual_slide(p,"15 · Troubleshooting","Do not bypass a safety gate","Camera missing → check fixed USB port and `/dev/v4l/by-path`.\n`hiwonder` import error → restore the robot vendor SDK/environment.\nServo state stuck at 500 or IMU zero → check board link and other `/dev/ttyAMA0` readers.\nONNX Runtime install failure → check 64-bit ARM OS and Python version.\nViewer unreachable → verify Pi IP, same Wi-Fi/LAN and port 8080.\nUnexpected movement → stop, power down safely and preserve logs.")
    add_manual_slide(p,"16 · Shutdown and release checks","Complete after every session","• Stop the script and verify all motion has stopped.\n• Restart normal robot services only after closing recorder/deployer processes.\n• Back up data and logs; record software, model and configuration versions.\n• Confirm the emergency stop, camera mapping, board/serial connection and approved recovery procedure with the robot owner.\n• Add the exact Ubuntu release, Python version and vendor SDK setup source before final release.")
    p.save(DOCS/"operation_manual.pptx")


if __name__ == "__main__":
    build_pdf(); build_project_deck(); build_manual_ubuntu()
    print("Created:", *(str(p) for p in sorted(DOCS.glob("*"))), sep="\n")
