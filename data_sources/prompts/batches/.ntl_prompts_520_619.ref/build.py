import csv
from pathlib import Path

try:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "openpyxl>=3.1.0"])
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

OUTPUT_CSV = Path("/Users/xingzhiyu/Documents/name-llm/data_sources/prompts/batches/ntl_prompts_520_619.csv")
OUTPUT_XLSX = Path("/Users/xingzhiyu/Documents/name-llm/data_sources/.ntl_prompts_520_619.ref/ntl_prompts_520_619.xlsx")
SUFFIX = "Write in about {n} words, as a single paragraph, with no headings or lists."

items = [
    # Engineering diagnosis, 520-529
    (130, "A battery-electric bus fleet loses range only on humid mornings, although battery health tests are normal. Diagnose the most plausible interacting causes and identify measurements that would distinguish them without assuming a single faulty component."),
    (150, "A pedestrian footbridge begins vibrating noticeably after solar panels are installed along its railings. Evaluate how altered stiffness, mass, damping, and wind behavior could contribute, and propose observations that would narrow the cause before structural modifications are approved."),
    (120, "A home heat pump starts short cycling after a smart thermostat is installed, even though outdoor temperatures are unchanged. Compare equipment, sensor, placement, and control-setting explanations, then describe which evidence should be checked first."),
    (140, "A warehouse conveyor jams at one transfer point immediately after a replacement belt is installed. Develop a diagnostic reasoning process that separates alignment, tension, package flow, and control-timing problems rather than simply recommending another replacement."),
    (110, "An irrigation pump loses prime overnight but operates normally once restarted. Compare several failure paths involving valves, suction lines, water level, and shutdown controls, and explain what pattern of evidence would support each one."),
    (160, "A water tank's level readings drift after a routine cleaning, while a manual gauge remains stable. Compare sensor fouling, pressure effects, calibration, and software filtering as explanations, and propose a small set of discriminating tests."),
    (100, "A bicycle's disc brakes howl only on wet descents after new pads are fitted. Explain the likely interaction among contamination, pad material, rotor condition, and rider technique, and suggest checks that do not compromise safety."),
    (150, "Elevator doors reopen repeatedly even when the doorway appears clear. Draft a fault-isolation process for a qualified technician that distinguishes obstruction sensors, door mechanics, controller inputs, and environmental interference, with safety taking priority over quick resets."),
    (130, "A three-dimensional printer begins shifting layers after a firmware update, but only during long prints. Assess whether firmware, acceleration settings, thermal behavior, or mechanical wear is most consistent with the evidence and describe useful controlled tests."),
    (170, "A community solar installation shows inverter clipping near noon while local grid voltage also rises. Diagnose how panel sizing, inverter limits, cable losses, and grid interaction could produce this pattern, then compare mitigation options without treating maximum output as the only goal."),

    # Agriculture and food systems, 530-539
    (140, "A farmer must choose between terminating a cover crop early to preserve soil moisture and letting it grow longer to build biomass and fix nitrogen. Compare the tradeoffs and explain which local measurements should drive the decision."),
    (120, "A greenhouse tomato grower is choosing between bumblebee colonies and mechanical vibration for pollination. Compare fruit set, labor, animal welfare, disease management, and operational reliability rather than reducing the choice to purchase cost."),
    (150, "Bottled milk spoils at a farmers market despite being stored in a refrigerated display. Analyze how transport, loading, door openings, thermometer placement, and product rotation could create hidden temperature abuse, and propose a traceable investigation."),
    (130, "A city wants to revise food date labels to reduce waste without weakening safety. Distinguish quality-based and safety-based dates, identify where consumer confusion arises, and propose a policy that does not rely on telling people to ignore risk."),
    (180, "Evaluate the claim that regenerative grazing always makes beef production carbon negative. Discuss soil-carbon saturation, measurement baselines, methane, land use, and timescale, and explain what evidence would make the claim credible for a particular farm."),
    (160, "An aquaculture producer is comparing fishmeal, soy, and insect-based feed. Assess nutritional performance, land and marine impacts, supply stability, cost, and possible unintended consequences, explaining why no single environmental metric is sufficient."),
    (140, "Compare seed banks with farmer-managed seed networks as strategies for preserving crop diversity. Explain how their strengths differ during ordinary years, after disasters, and when local adaptation is changing faster than stored collections."),
    (150, "A rooftop farm produces strong summer yields but consumes more water than expected. Design an evaluation that separates irrigation scheduling, container depth, crop choice, heat exposure, and leakage before recommending expansion."),
    (110, "A public health agency must communicate about food irradiation to a skeptical audience. Explain the benefits and limitations while addressing concerns about nutrition, residues, and worker safety without dismissing unfamiliarity as irrational."),
    (170, "Assess whether fair-trade certification is always the best way to support smallholder farmers. Consider certification costs, bargaining power, price premiums, auditing, and market access, and identify circumstances where a different trading arrangement might serve producers better."),

    # Rules, law, and civic governance, 540-549
    (170, "A landlord uses an algorithm that rejects applicants with any eviction record, including dismissed cases. Assess the policy's fairness, transparency, and due-process problems, then propose safeguards that preserve legitimate risk assessment without treating a database entry as guilt."),
    (130, "A public park introduces permits for drone photography. Balance recreation, wildlife disturbance, safety, privacy, and commercial activity, and explain when a targeted restriction would be more defensible than a blanket ban."),
    (160, "A digital newspaper archive receives requests to remove old but accurate reporting about private individuals. Develop criteria for balancing personal rehabilitation, continuing public interest, and the integrity of the documentary record."),
    (140, "A city allows cafe seating on sidewalks but wheelchair users can no longer pass comfortably at several locations. Propose an enforceable design and permitting approach that supports street life while treating accessible passage as essential infrastructure."),
    (180, "An employee reveals confidential internal documents to expose a serious safety violation. Analyze the ethical and institutional tension between whistleblower protection and confidentiality, including minimization, independent verification, retaliation risk, and accountable channels for disclosure."),
    (150, "A library wants to digitize books whose copyright owners cannot be located. Compare preservation and public access benefits with legal uncertainty, and describe safeguards such as diligent searches, withdrawal procedures, and limits on commercial use."),
    (160, "A school district uses stop-arm cameras to issue automatic citations to drivers who pass stopped buses. Evaluate effectiveness, evidence quality, notice, appeals, and error correction, explaining why road-safety goals do not eliminate due-process concerns."),
    (140, "A museum plans to publish three-dimensional replicas of sacred objects acquired from another community. Assess why digital access does not settle questions of consent and control, and propose a governance process that gives source communities meaningful authority."),
    (130, "A neighborhood seeks a strict nighttime noise ordinance against delivery vehicles while nearby residents depend on late-night services. Balance sleep, worker safety, business needs, and enforcement practicality with measures more specific than simply raising fines."),
    (170, "A transit agency retains individual trip histories to improve service planning. Evaluate the planning value against reidentification risks, and recommend limits on retention, access, aggregation, and independent oversight without assuming that removing names makes data anonymous."),

    # Media literacy and research interpretation, 550-559
    (150, "A viral preprint claims that a supplement improves memory, but the study has no control group and participants knew what they were taking. Critique the inference and describe the minimum additional evidence needed before the claim deserves coverage."),
    (100, "A chart shows a measure rising from 98 to 101 using a truncated vertical axis and no units. Explain why the visual may mislead, what context is missing, and what a responsible caption should say before the image is shared."),
    (140, "Only two percent of a fitness app's users answer a satisfaction survey, and nearly all responses are positive. Explain how self-selection could distort the result and propose a better sampling and follow-up strategy that includes disengaged users."),
    (160, "A researcher finds that neighborhoods with higher average incomes also have higher average school scores and concludes that raising any family's income will raise its child's scores. Identify the inferential leap and outline analyses that could test narrower claims."),
    (150, "An A/B test shows a signup increase during its first week, but the effect fades over the next month. Evaluate novelty, seasonality, user composition, and repeated exposure as explanations, and explain how the experiment should influence a launch decision."),
    (170, "Air-quality sensors are most likely to go offline during severe storms, and analysts simply discard the missing hours. Explain why this can bias estimates of typical pollution and storm impacts, then suggest reporting and modeling approaches that acknowledge the problem."),
    (160, "After protected bike lanes are installed, reported crashes fall along one corridor. Offer several explanations besides a direct safety effect, including exposure and reporting changes, and identify evidence that would help distinguish them."),
    (130, "A nutrition study tests forty foods and finds one statistically significant association with better concentration. Explain why multiple comparisons matter, what a cautious report should emphasize, and what kind of follow-up would make the finding more persuasive."),
    (120, "A podcast invites two commentators who disagree and concludes that the underlying science must be unsettled. Explain why balanced airtime alone cannot establish the weight of evidence, and describe what a listener should examine instead."),
    (180, "A headline says a common habit doubles the risk of a rare adverse outcome without giving the baseline rate or study design. Explain how absolute risk, relative risk, and observational evidence should shape a responsible rewrite of the headline."),

    # Accessibility and human-centered design, 560-569
    (130, "A website replaces visual CAPTCHAs with audio challenges, but users with hearing loss and auditory-processing difficulties still cannot pass reliably. Compare accessible security alternatives while recognizing that fraud prevention remains a real requirement."),
    (150, "A station's tactile guidance strips intersect the smoothest wheelchair route at a crowded entrance. Redesign the layout so blind pedestrians and wheelchair users are both considered from the start rather than forcing one group to detour."),
    (140, "An elevator offers only a voice-operated emergency interface. Identify who is excluded and propose a multimodal alternative that works for deaf users, people with speech disabilities, and anyone unable to speak during an emergency."),
    (160, "A museum replaces labels with touchscreens to modernize its galleries. Evaluate the change for visitors with low vision, limited dexterity, cognitive disabilities, and no interest in using a device, then recommend a more inclusive interpretation system."),
    (110, "A transit map relies almost entirely on red, green, and blue lines to distinguish routes. Redesign it to remain usable under color-vision differences, poor printing, and hurried viewing without making the map cluttered."),
    (130, "A benefits enrollment form uses legal terminology and asks for information in an order that confuses applicants. Explain how plain language, sequencing, examples, and error recovery can reduce cognitive burden without removing legally necessary detail."),
    (150, "Automatic captions struggle with names and equations in a technical lecture, yet the university treats them as a complete accessibility solution. Evaluate the remaining gaps and design a practical captioning and correction workflow."),
    (140, "A medication package is difficult for people with low vision or limited hand dexterity to use. Recommend changes to labeling, opening mechanisms, and dose identification while preserving child resistance and avoiding reliance on color alone."),
    (160, "A city replaces its public-service help desk with a text-only chatbot to cut waiting times. Assess who may be excluded and design a service model that keeps efficiency gains while providing accessible, accountable human assistance."),
    (170, "An emergency warning system relies mainly on smartphone text alerts and outdoor sirens. Evaluate who might miss or misunderstand warnings and propose a multimodal communication strategy that addresses sensory, language, cognitive, and connectivity barriers."),

    # Geography, logistics, and operations, 570-579
    (160, "A port operator must reduce congestion while shippers demand both lower prices and more reliable departure times. Analyze why optimizing each berth locally may worsen the system, and compare coordination measures using reliability as well as cost."),
    (150, "A rural grocery cooperative is choosing between direct delivery to scattered homes and neighborhood pickup hubs. Compare transport cost, freshness, access for people without cars, order density, and resilience when roads close."),
    (180, "An emergency agency must preposition supplies before an unpredictable flood season. Develop a decision framework for balancing uncertain demand, storage cost, shelf life, transport access, and the consequences of shortages without assuming perfect forecasts."),
    (140, "A ferry runs on time in isolation but passengers frequently miss the last connecting bus. Explain why published punctuality hides a service failure and recommend scheduling or coordination changes based on the whole journey."),
    (160, "A bicycle-sharing system has empty docks near offices every morning and full docks near apartments, then reverses the pattern in the evening. Interpret the flow and compare rebalancing strategies that do not rely solely on moving bicycles by truck."),
    (130, "During a snowstorm, an airport cannot clear every runway and taxiway at once. Propose a prioritization framework that considers runway condition, aircraft mix, emergency access, wind, and downstream delays rather than clearing areas by habit."),
    (170, "Several countries introduce incompatible digital customs-document systems to speed freight clearance. Assess how interoperability, identity, auditability, and commercial confidentiality affect whether digitization actually reduces border delays."),
    (150, "A food bank receives unpredictable donations with widely varying shelf lives. Design an inventory approach that reduces waste while preserving nutritional variety and fair distribution, explaining why first-in-first-out alone is inadequate."),
    (140, "A retailer is comparing parcel lockers with doorstep delivery. Evaluate failed-delivery costs, customer travel, accessibility, security, and neighborhood density, and explain why the cheaper option for the company may not be cheaper for the community."),
    (170, "A railway wants longer overnight maintenance windows to finish repairs faster. Compare fewer long closures with more frequent short ones, accounting for passenger alternatives, worker fatigue, setup time, and the risk of incomplete work."),

    # Professional ethics and workplace judgment, 580-589
    (180, "A supervisor asks an engineer to approve equipment before safety testing is complete because a contract deadline is near. Analyze the engineer's responsibilities, including documentation, escalation, refusal, and feasible interim limits, without treating silence as a neutral option."),
    (150, "A manager discovers that a top salesperson has been manipulating activity metrics without breaking explicit rules. Decide how to respond while addressing incentives, customer impact, consistency, and the message sent to the rest of the team."),
    (170, "A journalist verifies that hacked documents reveal a matter of substantial public interest but also contain private details. Analyze whether and how publication can be justified, focusing on authenticity, minimization, harm, and accountability rather than assuming leaked material must be published."),
    (160, "A clinic uses an algorithm to allocate scarce appointments, but clinicians sometimes see urgent cases the system ranks low. Design an oversight approach that preserves timely human judgment while detecting both algorithmic and clinician bias."),
    (130, "A social worker receives an expensive gift from a grateful client with limited income. Explain the boundary, dependency, and fairness concerns, and describe a response that respects the client's dignity without accepting inappropriate obligations."),
    (150, "An industry sponsor asks a university researcher not to publish unfavorable results that were not anticipated in the contract. Assess academic independence, contractual obligations, participant interests, and appropriate disclosure or escalation."),
    (140, "A product manager asks a developer to make subscription cancellation harder because growth targets are at risk. Evaluate the ethical problem with this design and propose an alternative way to improve retention without trapping users."),
    (160, "A recruiter finds that an automated screening tool rejects many candidates with career gaps and nonlinear work histories. Explain how historical data can encode this pattern and design an audit that includes candidates who never reached human review."),
    (150, "A researcher is pressured to remove an inconvenient outlier because a sponsor dislikes the resulting trend. Distinguish legitimate data-quality exclusion from motivated exclusion, and describe transparent analyses that preserve scientific integrity."),
    (130, "A customer-support agent wants to issue a refund beyond policy for someone facing a sudden hardship. Balance compassion, consistency, authority, and precedent, and propose what the agent and manager should each do next."),

    # Scientific reasoning and argument evaluation, 590-599
    (120, "An article argues that waking at five in the morning causes entrepreneurial success because several famous founders do it. Identify survivorship, selection, and causal problems, then rewrite the claim so it matches the evidence."),
    (170, "Class sizes fall and test scores rise in the same year that a new curriculum is introduced. Explain why the improvement cannot be assigned confidently to either change and propose a research design that separates their effects."),
    (160, "In a randomized trial, some participants stop taking the assigned treatment. Compare intention-to-treat and per-protocol analyses, explaining what question each answers and why reporting only the more favorable result can mislead."),
    (130, "A taste test displays brand labels before asking participants which drink tastes better. Explain how expectations can shape both experience and reporting, and design a blinding procedure that preserves the practical meaning of the result."),
    (150, "A study finds that adults who exercise more perform better on cognitive tests. Analyze confounding, reverse causality, and measurement issues, then describe evidence that would strengthen a causal interpretation."),
    (140, "A very large study detects a tiny performance difference with strong statistical significance. Explain why statistical and practical importance differ and describe how cost, baseline performance, and decision context should affect interpretation."),
    (160, "A university treats student teaching evaluations as a direct measure of learning. Evaluate this proxy metric in light of grading leniency, student expectations, accessibility, and possible bias, then suggest complementary evidence."),
    (170, "A careful replication finds an effect smaller than the original study but in the same direction. Explain why this is not simply a failure or a confirmation, considering precision, publication incentives, design differences, and cumulative evidence."),
    (150, "Researchers want to release participant-level data from a small town where occupations and medical histories could identify people. Balance scientific reproducibility with privacy and propose forms of controlled openness beyond simple name removal."),
    (180, "A screening model has high overall accuracy but produces poorly calibrated risk scores for several demographic groups. Explain why accuracy alone is insufficient and compare calibration, false-negative burdens, and decision thresholds when evaluating deployment."),

    # Creative writing with fresh settings, 600-609
    (140, "A sign-language interpreter at a diplomatic banquet realizes that two rival delegates are secretly exchanging affectionate jokes through her translations, although their public speeches remain hostile. Write the moment she decides what professional neutrality requires."),
    (130, "A sound recordist collecting elevator noises hears the same unusual apology spoken in different voices inside buildings across the city. Narrate the discovery through the recordist's growing suspicion that the message is intended for one particular listener."),
    (150, "An orchestra's page turner notices that the printed score changes whenever the conductor lies, turning rehearsals into an unsettling record of hidden motives. Write a scene in which the page turner tests the pattern during a crucial performance."),
    (120, "Two rival food-cart owners accidentally accept the same wedding catering job and must share one tiny kitchen tent. Write the argument that gradually reveals why each secretly admires the other's cooking."),
    (160, "A court stenographer realizes that a witness is quoting passages from her private journal, including an entry written only the night before. Write her immediate response while she tries to preserve an accurate official transcript."),
    (140, "A hotel housekeeper begins finding belongings that guests have not lost yet: a repaired watch, a missing button, and a letter that has not been written. Narrate the discovery of the pattern without explaining it too neatly."),
    (130, "A retired auctioneer hears their own unmistakable voice placing bids at an auction they never attended. Write the telephone call in which they try to buy the recording without revealing why it frightens them."),
    (120, "The custodian of a newly acquired meteorite becomes convinced that the rock is politely refusing to be weighed, producing a different answer whenever someone uses forceful language. Write a whimsical laboratory scene grounded in believable procedure."),
    (150, "A marathon runner and the driver of the course-sweeper vehicle begin exchanging brief messages through objects left along the route. Write the final kilometers of the race as their messages change from practical warnings to encouragement."),
    (170, "An emergency dispatcher coaching a caller through a crisis realizes the caller is describing the dispatcher's own childhood home, down to a hidden detail no listing would mention. Write the conversation while keeping the dispatcher focused on saving the caller."),

    # Constrained comparisons and decisions, 610-619
    (170, "A water utility can either replace its oldest pipes or repair a much larger network of moderately damaged ones with the same budget. Compare disruption, failure risk, uncertain condition data, and long-term maintenance before recommending a strategy."),
    (160, "A city can open only three cooling centers before a heat wave. Compare possible locations using transit access, neighborhood age, housing quality, and heat exposure, and explain how to avoid choosing sites solely because they are cheap."),
    (140, "A school library must serve both collaborative classes and students who need quiet to read. Compare an open-plan redesign with separate zones, accounting for supervision, acoustics, flexible scheduling, and students with sensory sensitivities."),
    (150, "A town is choosing between mandatory curbside compost collection and a voluntary opt-in program. Compare participation, contamination, cost, renters' access, and equity, then recommend a policy that can adjust if early results disappoint."),
    (170, "A downtown is considering a congestion charge or higher parking fees to reduce traffic. Compare who pays, travel alternatives, emissions, business effects, and revenue use, explaining why the policies are not interchangeable."),
    (160, "A clinic considers overbooking appointments because many patients do not arrive. Compare reduced idle time with longer waits, rushed visits, and loss of trust, and suggest safeguards for days when nearly everyone shows up."),
    (180, "A growing suburb must choose between electric buses and a tram line for its busiest corridor. Compare capital cost, operating flexibility, ridership uncertainty, construction disruption, accessibility, and future land-use changes without assuming the newest technology is automatically best."),
    (150, "A local newsroom must choose between a metered paywall and a voluntary membership model. Compare predictable revenue, audience reach, civic information access, and editorial independence, and explain what evidence should guide the decision."),
    (170, "A company must place a service in one cloud region or distribute it across several. Compare data residency, latency, cost, operational complexity, and failure recovery, and identify the business conditions that would justify each architecture."),
    (160, "A school with a fixed completion grant must choose between expanding small scholarships and adding a structured mentoring program. Compare immediate financial barriers, belonging, advising capacity, and measurable outcomes, then recommend how to evaluate the choice fairly."),
]

assert len(items) == 100, len(items)
rows = []
for offset, (target_length, body) in enumerate(items):
    prompt_id = 820 + offset
    target_length -= 30
    prompt = f"{body} {SUFFIX.format(n=target_length)}"
    rows.append((prompt_id, target_length, prompt))

assert [row[0] for row in rows] == list(range(820, 920))
assert len({row[2] for row in rows}) == 100
assert all(row[2].endswith(SUFFIX.format(n=row[1])) for row in rows)
assert all("\n" not in row[2] and "\r" not in row[2] for row in rows)

with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(["prompt_id", "target_length", "prompt"])
    writer.writerows(rows)

# Workbook counterpart used by the generation workflow; CSV is the requested deliverable.
wb = openpyxl.Workbook()
wb.properties.title = "ntl_prompts_520_619"
ws = wb.active
ws.title = "prompts"
ws.append(["prompt_id", "target_length", "prompt"])
for row in rows:
    ws.append(row)
header_fill = PatternFill("solid", fgColor="FFF2F2F2")
for cell in ws[1]:
    cell.font = Font(bold=True, color="FF1A1A1A")
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center")
ws.column_dimensions["A"].width = 14
ws.column_dimensions["B"].width = 16
ws.column_dimensions["C"].width = 120
for row in ws.iter_rows(min_row=2, max_row=101, min_col=3, max_col=3):
    row[0].alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "A2"
ws.auto_filter.ref = "A1:C101"
wb.save(OUTPUT_XLSX)

print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")
