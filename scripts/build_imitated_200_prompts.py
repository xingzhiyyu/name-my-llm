#!/usr/bin/env python3
"""Build 200 imitated prompts matching ntl_train_prompts_150_jitter_glm.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REF_CSV = ROOT / "data_sources" / "prompts/train_recon/ntl_train_prompts_150_jitter_glm.csv"
OUT_CSV = ROOT / "data_sources" / "prompts/imitated/ntl_prompts_imitated_200_jitter_glm.csv"
META_CSV = ROOT / "data_sources" / "prompts/imitated/ntl_prompts_imitated_200_jitter_glm_meta.csv"

ITEMS: list[tuple[str, str, str]] = [
    # --- physics (43) ---
    ("physics", "explain concept", "Explain the Chandrasekhar limit in an engaging way, describing the balance between electron degeneracy pressure and gravity in a white dwarf star, and explaining the mass limit (roughly 1.4 solar masses) that triggers collapse to a neutron star or supernova."),
    ("physics", "explain concept", "Write a short piece (one paragraph) on the Roche limit, explaining the tidal forces that stretch and shatter a moon or comet orbiting near a giant planet (such as Saturn), spreading its icy/rocky fragments into planetary rings."),
    ("physics", "explain concept", "Explain how Lagrange points (L1 through L5) create islands of gravitational equilibrium in a rotating two-body system, allowing space observatories (e.g., the James Webb Space Telescope or SOHO) to hold steady positions with minimal fuel, and note how L4 and L5 remain stable."),
    ("physics", "explain concept", "In a short passage, explain Olbers' paradox—why the night sky is dark rather than ablaze with starlight—and discuss how finite cosmic age, stellar lifetimes, and cosmic redshift resolve it for a general audience."),
    ("physics", "explain concept", "Write a short, vivid passage describing the cosmic distance ladder (parallax, Cepheid variable stars, the Tully-Fisher relation, and Type Ia supernovae), explaining how astronomers calibrate and link these overlapping rungs to measure the vast scale of the universe."),
    ("physics", "explain concept", "Explain, in a short piece of prose, the Casimir effect (how closely spaced, uncharged metal plates exclude certain vacuum wavelengths and feel an inward quantum force from empty space)."),
    ("physics", "explain concept", "Write a vivid, accessible passage explaining a Bose-Einstein condensate, describing the quantum transition near absolute zero that causes individual bosonic atoms to lose their identity and overlap as a single, coherent matter wave (one macroscopic quantum state)."),
    ("physics", "describe/narrate", "Write a short, poetic/lyrical passage celebrating sonoluminescence and how sound waves collapse tiny gas bubbles in water to emit fleeting flashes of starlight—no headings, evocative imagery encouraged."),
    ("physics", "describe/narrate", "Write a vivid, poetic description explaining what Cherenkov radiation is and how charged particles outpace light in water/glass, using evocative, poetic language on its eerie blue glow and optical shockwave."),
    ("physics", "explain concept", "Write a short piece exploring magnetic reconnection, describing the sudden snapping and rejoining of tangled magnetic field lines in the Sun's corona that releases stored magnetic energy as solar flares, particle beams, shock waves, and coronal mass ejections."),
    ("physics", "explain concept", "Write a short, vivid/evocative passage explaining tidal locking—how gravitational torque and internal friction gradually slow a moon's or exoplanet's spin until one hemisphere remains permanently turned toward its partner, locking it in synchronous rotation."),
    ("physics", "explain concept", "Explain the concept of planetary differentiation (the 'iron catastrophe'), describing the process through which heat from early impacts, gravitational compression, and radioactive decay melted young worlds so dense metals sank into cores while lighter silicates rose into mantles and crusts."),
    ("physics", "explain concept", "Write a short passage explaining the 'Snowball Earth' hypothesis—how runaway ice-albedo feedback covered the planet in glaciers until volcanic carbon dioxide accumulated enough to thaw the oceans."),
    ("physics", "explain concept", "Explain, in a short passage, how Milankovitch cycles (gradual shifts in Earth's axial tilt, precession, and orbital eccentricity) pace the advance and retreat of ice ages over tens of thousands of years."),
    ("physics", "explain concept", "Explain why midday skies appear blue and sunsets burn red, connecting Rayleigh scattering by atmospheric molecules (such as nitrogen and oxygen) to the wavelength of sunlight and its shifting path through the air."),
    ("physics", "describe/narrate", "Write a short, poetic/vivid passage describing triboluminescence (the faint blue sparks released when quartz crystals are crushed or adhesive tape is peeled in darkness), using evocative/literary imagery."),
    ("physics", "describe/narrate", "Write an evocative, poetic/literary passage describing superfluid helium-4 cooled below the lambda point, depicting the strange behavior of a frictionless liquid that climbs container walls, forms quantized vortices, and slips through microscopic pores."),
    ("physics", "explain concept", "Explain, in a short passage, how quantum tunneling lets protons in the Sun's core fuse despite lacking the thermal energy needed classically."),
    ("physics", "explain concept", "Explain Emmy Noether's theorem in clear terms, describing the deep connection between continuous symmetries of nature (e.g., time invariance, spatial translation, and rotation) and its fundamental conservation laws (energy, momentum, and angular momentum)."),
    ("physics", "explain concept", "Write a short passage contrasting Doppler redshift from receding galaxies with gravitational redshift, explaining how photons lose energy as they climb out of deep spacetime wells (and how both can be measured in astronomical spectra)."),
    ("physics", "describe/narrate", "Write a vivid, poetic passage depicting millisecond pulsars spinning hundreds of times a second, sweeping narrow beams of radio waves across space like cosmic lighthouses of astonishing precision—explaining how their stable tick helps astronomers detect ripples in spacetime."),
    ("physics", "describe/narrate", "Write a vivid, scientifically-grounded description of magnetars, conveying their extreme magnetic fields, warped atomic electron clouds, cracked neutron-star crusts, and sudden bursts of gamma rays in evocative/literary prose."),
    ("physics", "describe/narrate", "Write a dramatic, metaphor-rich description of a kilonova (the violent collision of two neutron stars), using evocative, literary prose to explain its role in forging heavy elements like gold, platinum, and uranium."),
    ("physics", "describe/narrate", "In one vivid, poetic paragraph, describe gravitational lensing and Einstein rings, using evocative imagery of massive galaxy clusters acting as crooked cosmic magnifying lenses that bend, stretch, and duplicate ancient starlight."),
    ("physics", "explain concept", "Explain why matter spiraling toward a black hole flattens into a glowing accretion disk rather than plunging straight inward, emphasizing angular momentum, orbital shear, magnetic turbulence, and viscous heating (making it clear for a general audience)."),
    ("physics", "explain concept", "Write a short piece (of varying length) on Poynting-Robertson drag, describing the radiation pressure and orbital drag that cause sunlight to drain momentum from microscopic interplanetary dust until it spirals toward the Sun."),
    ("physics", "explain concept", "In a single paragraph, explain how Earth's magnetosphere traps energetic solar and cosmic particles within the Van Allen radiation belts (forming concentric toroidal rings of plasma that shield the surface and atmosphere from radiation)."),
    ("physics", "explain concept", "Write a short, descriptive passage explaining geomagnetic reversals—how cooling basaltic lava along mid-ocean ridges locks in alternating magnetic stripes that record the planet's flipping poles over millions of years."),
    ("physics", "explain concept", "Explain the Eddington luminosity limit—the balance between outward radiation pressure and inward gravity in luminous stars or quasars."),
    ("physics", "explain concept", "Write a short, evocative/literary passage explaining baryon acoustic oscillations—the ancient sound waves that rippled through hot primordial plasma and froze as faint rings in the cosmic distribution of galaxies."),
    ("physics", "explain concept", "Explain the triple-alpha process and Fred Hoyle's predicted nuclear resonance and explain why an unlikely energy level inside red giant stars makes cosmic carbon—and life—possible."),
    ("physics", "explain concept", "Explain the quantum Zeno effect in an engaging way, describing the mechanism through which frequent measurement freezes a quantum system's evolution (much like the proverb of a watched pot that never boils)."),
    ("physics", "explain concept", "Explain, in prose, the Aharonov-Bohm effect (how charged particles pick up measurable phase shifts from electromagnetic potentials even in regions with zero magnetic field)."),
    ("physics", "explain concept", "Write a short passage explaining Maxwell's demon and Landauer's principle, describing the thermodynamic link between erasing information from memory, heat dissipation, and the preservation of the second law (resolving a century-old paradox)."),
    ("physics", "explain concept", "Write a short piece (of varying length) on Anderson localization, describing the wave-interference mechanism that lets strong random disorder inside a crystal or medium trap waves in place rather than letting them diffuse."),
    ("physics", "describe/narrate", "Write a vivid, poetic passage about Kármán vortex streets, using rich visual imagery of alternating chains of swirling eddies shed behind mountain islands in cloud decks or bridge piers in rivers."),
    ("physics", "describe/narrate", "Write a dramatic, scientifically-informed passage explaining rogue ocean waves, describing the nonlinear focusing that concentrates scattered sea swells into sudden, towering walls of water—evoking the awe and terror of sailors encountering them."),
    ("physics", "explain concept", "Explain the concept of piezoelectricity (the generation of voltage when asymmetric crystals such as quartz are squeezed), using everyday examples like spark igniters, microphones, and precision quartz clocks."),
    ("physics", "describe/narrate", "Write a short, poetic/descriptive passage depicting acoustic levitation, portraying standing sound waves that suspend tiny droplets of liquid motionless in pockets of low pressure without physical contact (using evocative/poetic imagery)."),
    ("physics", "explain concept", "Explain the Coriolis effect from the perspective of an observer on a rotating planet, using clear imagery of how Earth's spin deflects winds and currents into spiraling storms and ocean gyres."),
    ("physics", "describe/narrate", "In a short piece of evocative prose, describe the Oort cloud—a distant spherical shell of icy comets drifting in near-total darkness at the outer edge of solar gravity."),
    ("physics", "explain concept", "Explain how transit spectroscopy allows astronomers to read the chemical makeup of distant exoplanet atmospheres (such as water vapor, methane, and sodium) from subtle dips in starlight across different wavelengths."),
    ("physics", "describe/narrate", "In a vivid, evocative passage, portray a traveler standing along the permanent twilight ring of a tidally locked 'eyeball' exoplanet, contrasting its scorching noon sky, frozen dark hemisphere, and perpetual gale-force winds."),

    # --- biology (37) ---
    ("biology", "explain concept", "Explain, in a short passage, how migratory songbirds sense Earth's magnetic field through radical-pair quantum reactions in retinal cryptochrome proteins, turning subtle spin chemistry into an internal compass for seasonal travel."),
    ("biology", "describe/narrate", "Write a vivid, evocative, poetic description of a 'whale fall,' portraying how a sunken whale carcass on the abyssal floor sustains generations of hagfish, bone-eating worms, and chemosynthetic microbes for decades—turning a single death into a deep-sea oasis."),
    ("biology", "explain concept", "Write a short piece exploring how bdelloid rotifers survive complete drying for years (cryptobiosis) and repair their shattered DNA by borrowing foreign genes from bacteria, fungi, and plants."),
    ("biology", "explain concept", "Explain horizontal gene transfer in bacteria, describing how plasmids, viruses, and conjugation let unrelated microbes trade antibiotic resistance and metabolic traits (and how this reshapes traditional evolutionary trees)."),
    ("biology", "explain concept", "Explain quorum sensing in bacteria (how single-celled microbes tally neighbor density via secreted autoinducers to trigger coordinated group behavior like bioluminescence or biofilm formation), using vivid, intuitive language."),
    ("biology", "explain concept", "Write a short passage explaining how bacteriophages (viruses that hunt bacteria) turn over marine microbial populations every day and drive the global cycling of oceanic carbon, nitrogen, and nutrients."),
    ("biology", "describe/narrate", "Write a vivid, metaphor-rich descriptive passage about leafcutter ants farming underground fungal gardens, describing how worker castes harvest leaves, tend cultivars, and rely on antibiotic-producing bacteria, framing it as an ancient agricultural civilization/economy."),
    ("biology", "describe/narrate", "Write a short, evocative/literary passage describing coral reef cleaning stations, portraying tiny cleaner wrasses that remove parasites from larger predators under an unspoken truce/pact of mutual benefit."),
    ("biology", "explain concept", "Explain the biology of naked mole-rats—describing their insect-like eusocial colonies, tolerance for suffocating subterranean burrows, and remarkable resistance to cancer and aging—in a concise explanatory passage."),
    ("biology", "describe/narrate", "Write a vivid, sensory description of the bombardier beetle's chemical defense, explaining how twin internal chambers (hydroquinone/hydrogen peroxide reservoirs and a catalytic reaction chamber) fire a boiling, pressurized spray."),
    ("biology", "explain concept", "Explain how monarch butterflies complete their multi-generational migration across North America—using a circadian clock in their antennae and the sun's shifting arc to navigate across thousands of miles over generations that have never met."),
    ("biology", "describe/narrate", "Write a short, poetic/lyrical passage celebrating lichens (symbiotic partnerships between fungi and algae/cyanobacteria) and their quiet persistence in dissolving bare volcanic rock into Earth's earliest soil—no headings, evocative imagery encouraged."),
    ("biology", "explain concept", "Explain how an axolotl regenerates an entire severed limb without scarring, describing the cellular reprogramming that forms a blastema and rebuilds bone, muscle, nerves, and skin (contrasting it with mammalian scarring)."),
    ("biology", "explain concept", "Write a short passage explaining how electric eels stack thousands of modified muscle cells (electrocytes) in series like living batteries to navigate murky rivers, communicate, and stun prey."),
    ("biology", "explain concept", "Explain how archerfish compensate for light refraction at the air-water boundary, calculating bending angles and spitting precise water jets to knock insects off overhanging leaves (using clear/accessible prose)."),
    ("biology", "describe/narrate", "Write a vivid, poetic passage about the mimic octopus, using evocative/poetic language on its ability to reshape its skin color, posture, and swimming motion to impersonate venomous sea snakes, flatfish, and lionfish."),
    ("biology", "explain concept", "Write a short passage explaining daily torpor in hummingbirds, describing the metabolic plunge (dropping body temperature, oxygen demand, and heart rate) that lets these tiny birds survive cold nights."),
    ("biology", "explain concept", "Explain the physiological adaptations (e.g., high-affinity hemoglobin, enlarged lungs, and dense capillaries) that enable bar-headed geese to fly over the thin, freezing peaks of the Himalayas."),
    ("biology", "explain concept", "Explain, in prose, how prions act as infectious proteins without DNA or RNA—describing the structural templating process through which a single misfolded protein converts healthy neighbors into spreading, fatal aggregates."),
    ("biology", "explain concept", "Explain telomere shortening and the Hayflick limit in simple, general terms, framing the protective DNA caps on chromosomes as a cellular countdown clock that limits somatic division/renewal."),
    ("biology", "explain concept", "Write a short piece describing apoptosis (programmed cell death), framing it not as biological failure but as quiet sculpting that carves embryonic fingers, prunes neural circuits, and eliminates damaged cells."),
    ("biology", "explain concept", "Write a short passage explaining autophagy (how cells dismantle and recycle worn-out organelles during fasting or stress), framing it as an ancient internal housekeeping/renewal system."),
    ("biology", "explain concept", "Write a short passage describing the glymphatic system, describing the nocturnal cleansing flow of cerebrospinal fluid that flushes metabolic waste (such as beta-amyloid) from the sleeping brain through expanded interstitial channels."),
    ("biology", "explain concept", "Explain synaptic pruning during childhood and adolescence—emphasizing how the developing brain achieves higher efficiency by trimming weak connections rather than only adding new synapses—in a short explanatory passage."),
    ("biology", "explain concept", "Explain how gut microbes communicate with the brain along the vagus nerve and through chemical metabolites (e.g., short-chain fatty acids and neurotransmitter precursors), describing the bidirectional biological dialogue of the gut-brain axis."),
    ("biology", "describe/narrate", "Write a vivid, poetic passage explaining structural coloration in Morpho butterfly wings and peacock feathers, describing how microscopic surface ridges scatter and interfere with light rather than relying on chemical pigments."),
    ("biology", "describe/narrate", "Write a vivid, evocative passage about velvet worms firing twin jets of protein slime that whip into sticky nets and harden under tension to snare prey, portraying it in dynamic/evocative prose."),
    ("biology", "describe/narrate", "Write a short, evocative/literary passage describing serotinous pine cones staying sealed in resin for decades until wildfire heat melts them open to sow seeds in fresh ash—portraying fire as an agent of renewal/rebirth."),
    ("biology", "explain concept", "Explain how mangrove trees thrive in flooded, salty tidal mud using salt-filtering roots and snorkel-like breathing tubes (pneumatophores) that rise above the tide."),
    ("biology", "describe/narrate", "Write a lyrical, poetic/literary passage depicting mass coral spawning, when entire reefs release clouds of gametes in synchrony beneath specific phases of the lunar cycle—turning the night sea into an upside-down snowstorm."),
    ("biology", "explain concept", "Write a short passage explaining why horseshoe crabs have blue copper-based blood (hemocyanin) and how their immune cells guard modern vaccines and medical devices against bacterial toxins."),
    ("biology", "describe/narrate", "Write an eerie, vivid, poetic/descriptive passage about parasitic Cordyceps fungi hijacking carpenter ants—steering them up plant stems and locking their jaws in a final death grip—evoking the unsettling loss of biological agency."),
    ("biology", "describe/narrate", "Write a short, descriptive/evocative passage describing thermogenic plants (such as eastern skunk cabbage) generating metabolic heat to melt surrounding snow and lure early-spring pollinators."),
    ("biology", "explain concept", "Explain how echolocating bats adjust call pitch to compensate for flight-induced Doppler shifts (and how some tiger moths jam that sonar in midair), in a concise explanatory passage."),
    ("biology", "explain concept", "Write a short passage explaining the keystone role of sea otters in Pacific kelp forests, tracing their appetite for sea urchins and how it keeps coastal ecosystems from collapsing into barren reefs."),
    ("biology", "explain concept", "Write a short passage explaining 'Mitochondrial Eve,' explaining why tracing unbroken maternal DNA back to one ancient woman does not imply she was the only woman alive at the time."),
    ("biology", "explain concept", "Explain how microscopic stomatal guard cells on plant leaves swell and shrink to balance carbon dioxide uptake for photosynthesis against dangerous water loss (acting as living hydraulic valves)."),

    # --- philosophy (28) ---
    ("philosophy", "explain concept", "Explain the Sorites paradox (the heap of sand), using the example of removing grains one by one to explore why vague everyday concepts resist sharp logical/mathematical boundaries."),
    ("philosophy", "argue/opinion", "Discuss Pascal's wager as an exercise in decision theory under infinite stakes, examining both its pragmatic appeal and the classic 'many gods' objection in a short reflective passage."),
    ("philosophy", "explain concept", "In a short piece, explain Newcomb's paradox (the choice between taking both boxes or only the opaque box from a near-infallible predictor) and what it reveals on causal versus evidential reasoning."),
    ("philosophy", "argue/opinion", "Write a short passage explaining Bertrand Russell's celestial teapot analogy and what it implies for the burden of proof in unfalsifiable metaphysical/religious claims."),
    ("philosophy", "explain concept", "Write a short reflective passage reinterpreting Plato's allegory of the cave for modern life, exploring how prisoners mistake curated shadows and projections for genuine reality—and how turning toward the light feels painful at first."),
    ("philosophy", "explain concept", "Explain Zeno's paradox of Achilles and the tortoise, describing the puzzle of subdividing motion into infinitely many steps and how calculus (and convergent infinite series) finally resolved it."),
    ("philosophy", "explain concept", "Explain Ludwig Wittgenstein's 'beetle in a box' thought experiment and how it challenges the idea of a purely private language for inner sensations/qualia."),
    ("philosophy", "explain concept", "Explain Edmund Gettier's challenge to defining knowledge as 'justified true belief,' using a brief everyday example (e.g., broken clocks or mirages) where someone holds a true belief purely through luck."),
    ("philosophy", "explain concept", "Write a short reflective passage on Buridan's ass—the starving donkey frozen midway between identical bales of hay—exploring rational choice and agency when reasons tie completely."),
    ("philosophy", "explain concept", "Explain Molyneux's problem (whether a person blind from birth who suddenly gains sight could immediately tell a sphere from a cube by vision alone) and its implications for perception and empiricism."),
    ("philosophy", "describe/narrate", "Write a short, reflective passage exploring the Japanese aesthetic concepts of wabi-sabi and kintsugi, describing through examples from pottery, wood, and nature how visible repair honors impermanence rather than hiding fracture."),
    ("philosophy", "argue/opinion", "Write a short philosophical reflection on Nietzsche's thought experiment of eternal recurrence, framing it as an existential test of whether we genuinely affirm our lives, choices, and suffering."),
    ("philosophy", "argue/opinion", "In a short piece of prose, explore Albert Camus's reading of the Myth of Sisyphus, arguing how lucid awareness of absurd, endless labor can become a source of defiance rather than despair."),
    ("philosophy", "explain concept", "Explain the problem of moral luck using the example of reckless drivers whose outcomes differ by pure chance, questioning how fairness governs blame, intention, and moral responsibility."),
    ("philosophy", "explain concept", "Explain Derek Parfit's non-identity problem, exploring how major policy choices alter that future individuals come to exist and complicate our moral duties toward coming generations."),
    ("philosophy", "argue/opinion", "Discuss Ursula K. Le Guin's 'Those Who Walk Away from Omelas' as a moral thought experiment, examining whether collective joy and flourishing can ever justify one hidden victim."),
    ("philosophy", "explain concept", "Write a short passage explaining panpsychism (the view that rudimentary conscious experience is a fundamental feature of matter) and how proponents offer it as an alternative to dualism and materialism."),
    ("philosophy", "explain concept", "Explain Thomas Nagel's question 'What is it like to be a bat?' and why objective, third-person physics struggles to capture first-person subjective experience (qualia)."),
    ("philosophy", "explain concept", "Explain David Hume's 'is-ought' problem, using simple examples to clarify why no collection of purely factual statements can logically compel a moral prescription on its own."),
    ("philosophy", "explain concept", "Explain Karl Popper's criterion of falsifiability, describing how the willingness to risk refutation separates empirical science from theories that explain away every outcome (like astrology or unfalsifiable dogma)."),
    ("philosophy", "explain concept", "Explain Thomas Kuhn's concept of paradigm shifts, describing the process through which stubborn anomalies eventually shatter normal science and transform how researchers see the world (e.g., the Copernican or quantum revolutions)."),
    ("philosophy", "argue/opinion", "Write a short reflective passage about Hannah Arendt's phrase 'the banality of evil,' exploring how thoughtless conformity within bureaucracies enables ordinary people to commit atrocities."),
    ("philosophy", "explain concept", "Explain Baruch Spinoza's monism in accessible terms, describing how he viewed mind and matter not as separate substances but as two attributes of one unified reality."),
    ("philosophy", "explain concept", "Write a short piece (a few sentences to a paragraph) exploring the Stoic dichotomy of control, explaining how separating choices within our agency from external fortune anchors inner calm and resilience."),
    ("philosophy", "argue/opinion", "Write a short reflective passage examining Lucretius's symmetry argument on death (comparing nonexistence after death to the eternity before birth) and whether it genuinely quiets mortal dread."),
    ("philosophy", "argue/opinion", "In a short reflective passage, discuss what qualities (such as sentience, self-awareness, or the capacity for suffering) ought to define moral status for non-human animals and artificial minds."),
    ("philosophy", "explain concept", "Explain Miranda Fricker's concept of epistemic injustice, contrasting testimonial dismissal with hermeneutical gaps where speakers lack shared words for their own experience."),
    ("philosophy", "explain concept", "In a short piece of prose, contrast reductionism with strong emergence in the philosophy of mind, asking whether consciousness is 'nothing over and above' neural activity."),

    # --- creative prose (21) ---
    ("creative prose", "story/fiction", "Write a short, atmospheric/evocative piece of creative prose set at first light in an abandoned coastal lighthouse just after a winter storm, rich with sensory imagery of salt, wind, and iron."),
    ("creative prose", "story/fiction", "Write a vivid, sensory piece (first-person or second-person) about a watchmaker repairing a century-old brass pocket watch at midnight, emphasizing physical texture, magnification, oil, springs, and quiet patience."),
    ("creative prose", "describe/narrate", "Write a lyrical, second-person descriptive passage about walking through the exposed stone ruins of a drowned coastal village during an extreme low tide, evoking the vanished lives beneath the sea."),
    ("creative prose", "story/fiction", "Write a short, evocative/literary piece of creative prose (of varying length) set on the platform of a snowbound mountain train station minutes before the last locomotive departs."),
    ("creative prose", "story/fiction", "Write a short, imaginative piece (fiction/creative prose) about a cartographer charting an archipelago whose sandbars and channels rearrange themselves after each spring tide—trying to draw lines that refuse to hold still."),
    ("creative prose", "describe/narrate", "Write a vivid, sensory passage set in a glass botanical conservatory at night when summer rain drums steadily against the arched panes overhead, rich with scents of damp earth and ferns."),
    ("creative prose", "describe/narrate", "Write a short, tactile/sensory passage capturing a glassblower shaping molten silica at dusk, emphasizing physical heat, breath, gravity, and cooling color over technical description."),
    ("creative prose", "story/fiction", "Write a quiet, eerie piece of flash fiction/prose from the first-person (or close third-person) perspective of an Arctic radio operator logging faint shortwave numbers stations during polar night."),
    ("creative prose", "story/fiction", "Write a short reflective passage about discovering an unmailed, folded letter tucked between the pages of a worn secondhand hardcover book, evoking the lives of its unknown writers."),
    ("creative prose", "describe/narrate", "Write a vivid, first-person (or second-person) descriptive passage about slipping beneath Antarctic sea ice into cathedral-blue water lit from above by frozen skylights."),
    ("creative prose", "describe/narrate", "Write a lyrical, poetic/literary passage depicting a humid August afternoon as thousands of cicadas swell into a vibrating wall of sound and suddenly fall silent together."),
    ("creative prose", "describe/narrate", "Write a short, sensory piece about a luthier tapping raw spruce soundboards with a knuckle, listening for pitch, sustain, and hidden resonance in the wood."),
    ("creative prose", "describe/narrate", "Write a vivid, poetic description of total solar eclipse totality sweeping across a desert canyon (sudden twilight, cooling wind, confused birds, and the silver corona)."),
    ("creative prose", "story/fiction", "Write a warm/sensory piece following a night-shift baker shaping rows of fermented loaves by flour-dusted lamp light before the city wakes, rich with imagery of yeast, crust, and steam."),
    ("creative prose", "describe/narrate", "Write a short, evocative/literary passage describing an archivist unrolling brittle ancient papyrus under raking side-light as faded ink strokes gradually reappear."),
    ("creative prose", "describe/narrate", "Write a quiet, lyrical/poetic piece about standing on the wooden deck of an early-morning ferry gliding through a fog-choked fjord."),
    ("creative prose", "story/fiction", "Write a short descriptive piece (fiction/creative prose) about a solitary meteorologist releasing a hydrogen weather balloon to biting pre-dawn frost and watching its small lantern vanish in cloud."),
    ("creative prose", "describe/narrate", "Write a vivid, poetic/descriptive passage set in the timber loft of an empty cathedral pipe organ as its windchests pressurize and its reeds prepare for the first low chord."),
    ("creative prose", "describe/narrate", "Write a short, intimate/sensory piece about a botanical illustrator racing against afternoon heat to paint an orchid's translucent petals before they wilt."),
    ("creative prose", "describe/narrate", "Write a short, lyrical/poetic passage watching long V-formations of migrating cranes cross the face of an oversized orange harvest moon."),
    ("creative prose", "describe/narrate", "Write a dramatic, sensory description of a bell-founder pouring molten bronze into a buried earthen mold, capturing sparks, steam, and expectant silence."),

    # --- mathematics (20) ---
    ("mathematics", "explain concept", "Explain the birthday paradox in an engaging, intuitive way, clarifying how just twenty-three people in a room create better than even odds of a shared birthday (using pairwise comparisons rather than single matches)."),
    ("mathematics", "explain concept", "Explain Benford's law—why leading digits like '1' appear far more often than '9' in river lengths, city populations, and tax returns—connecting it to scale invariance and logarithmic spacing."),
    ("mathematics", "explain concept", "In a short piece, explain Simpson's paradox using a concrete example (such as medical treatments or university admissions), explaining how a statistical trend reverses completely when hidden subgroups are combined."),
    ("mathematics", "explain concept", "Explain Kenneth Arrow's impossibility theorem exploring why no ranked-choice voting system with three or more candidates can satisfy all basic fairness axiom (e.g., non-dictatorship and independence of irrelevant alternatives) at once."),
    ("mathematics", "explain concept", "Write a short, poetic/lyrical passage celebrating Euler's identity (e^(i*pi) + 1 = 0), explaining how it binds exponential growth, rotation, geometry, and arithmetic in one unexpected equation."),
    ("mathematics", "explain concept", "Explain Georg Cantor's diagonal argument, describing how a simple digit-flipping construction proves the real numbers form a strictly larger infinity than the counting integers (even though both sets are infinite)."),
    ("mathematics", "explain concept", "Explain the central limit theorem in simple/accessible prose, describing how summing many independent random fluctuations sculpts a smooth bell curve regardless of individual distributions (like dice rolls or measurement errors)."),
    ("mathematics", "explain concept", "Explain Bayes' theorem using a rare-disease screening scenario and explain why neglecting base rates misleads intuition even when a diagnostic test boasts high accuracy."),
    ("mathematics", "explain concept", "Explain the pigeonhole principle, using everyday examples (such as matching socks or identical hair counts in a crowded city) to illustrate how simple counting forces unavoidable collisions."),
    ("mathematics", "explain concept", "Write a short passage recounting Euler's solution to the Seven Bridges of Königsberg, explaining how stripping away geometry left pure connectivity/topology and founded graph theory."),
    ("mathematics", "explain concept", "Explain Brouwer's fixed-point theorem using an intuitive analogy (e.g., stirring coffee or crumpling a city map inside the city) and explain why at least one point remains unmoved."),
    ("mathematics", "explain concept", "Write a short passage explaining the 'hairy ball theorem' in topology and explain why you cannot comb a fuzzy sphere flat without a cowlick (and why Earth's atmosphere must always have windless eyes/calm spots)."),
    ("mathematics", "explain concept", "Explain Gabriel's horn (a trumpet-shaped solid of revolution with finite volume yet infinite surface area), highlighting the contrast between infinite series behave differently for area and volume."),
    ("mathematics", "explain concept", "In a short passage, explain deterministic chaos and the Lorenz attractor, describing how simple weather equations trace trajectories that never repeat yet remain confined in a butterfly-shaped region of phase space (illustrating sensitive dependence on initial conditions)."),
    ("mathematics", "explain concept", "Explain Braess's paradox in traffic networks, describing how opening an extra shortcut road can paradoxically worsen commute times for all drivers (when selfish routing shifts equilibrium)."),
    ("mathematics", "explain concept", "Explain the difference between the law of large numbers and the gambler's fallacy and explain why long-run averages dilute streaks rather than actively balancing past luck."),
    ("mathematics", "explain concept", "Write a short piece introducing non-Euclidean hyperbolic geometry (a saddle-curved space where parallel lines diverge and triangle angles sum to less than 180 degrees), using vivid geometric imagery."),
    ("mathematics", "explain concept", "Explain, in a short essay-style response, Zipf's law in word frequencies and city sizes."),
    ("mathematics", "explain concept", "Explain the prime number theorem—contrasting the jagged, unpredictable local gaps between individual primes with their smooth logarithmic thinning at cosmic scale—in a concise explanatory passage."),
    ("mathematics", "explain concept", "Explain stationary distributions in Markov chains using the example of riffle-shuffling a deck of cards, describing how repeated random transitions erase memory of the starting order (converging to a steady equilibrium)."),

    # --- history (16) ---
    ("history", "describe/narrate", "Write an evocative passage describing the 1947 discovery of the Dead Sea Scrolls in desert caves above Qumran, exploring how sealed clay jars preserved fragile texts for two millennia."),
    ("history", "describe/narrate", "Write a vivid, dramatic passage about the 1883 eruption of Krakatoa, explaining how its acoustic shockwave circled Earth multiple times and telegraph cables carried news around the globe within hours."),
    ("history", "explain concept", "Write a short passage about Viking 'sunstones' (light-splitting calcite crystals that may have helped Norse mariners locate the hidden sun beneath thick North Atlantic cloud and fog)."),
    ("history", "describe/narrate", "Write a reflective, sensory passage on the plaster casts of Pompeii, explaining how hardened volcanic ash preserved hollow impressions of ordinary human gestures, fabrics, and fear in a frozen instant."),
    ("history", "describe/narrate", "Write a vivid historical passage about 1816—the 'Year Without a Summer' triggered by Mount Tambora's eruption—connecting volcanic haze to crop failures, crimson skies, and literary darkness."),
    ("history", "explain concept", "Explain how the Phoenician alphabet transformed ancient literacy by replacing hundreds of complex pictorial signs with roughly two dozen phonetic letters representing spoken consonants (making reading/writing accessible beyond elite scribes)."),
    ("history", "describe/narrate", "Write a short narrative passage recounting Dr. John Snow's 1854 Broad Street cholera map, describing how plotting deaths on street paper exposed waterborne contagion before germ theory prevailed."),
    ("history", "explain concept", "Write a short, vivid passage describing John Harrison's marine chronometers and explain why keeping accurate home time on a pitching ship finally solved the lethal problem of ocean longitude."),
    ("history", "describe/narrate", "Write an evocative historical passage about the Banda Islands' nutmeg monopoly in the seventeenth century, exploring how a single volcanic spice drew global empires to brutal maritime rivalry."),
    ("history", "describe/narrate", "Write a vivid, poetic/descriptive passage depicting Baghdad's medieval House of Wisdom, portraying scholars rendering Greek, Persian, and Sanskrit treatises in Arabic to synthesize astronomy, medicine, and algebra."),
    ("history", "explain concept", "Write a short, evocative/literary account of the Dutch Tulip Mania of 1637, describing how viral striped petals, tavern auctions, and futures contracts fueled speculative frenzy before collapsing overnight."),
    ("history", "describe/narrate", "Write an engaging piece about nineteenth-century New England's ice trade, explaining how Frederic Tudor shipped sawn pond ice packed in sawdust across oceans to tropical ports."),
    ("history", "explain concept", "Explain, in a short passage, why ancient Roman harbor concrete survived millennia of pounding waves, describing how volcanic pozzolana ash and lime clasts allow cracks to heal in seawater."),
    ("history", "describe/narrate", "Write a short, evocative/literary passage depicting medieval monastic scriptoria, where scribes copied manuscripts onto calfskin parchment through silent winters by tallow lamp and iron-gall ink."),
    ("history", "explain concept", "Write a short, evocative/literary passage describing Michael Ventris's 1952 decipherment of Linear B, describing how cracked Bronze Age clay tablets from Knossos and Pylos revealed an archaic form of Greek."),
    ("history", "describe/narrate", "Write a vivid historical passage about London's 'Great Stink' of 1858, describing how a scorching summer along the Thames forced Parliament to build Joseph Bazalgette's monumental sewer network."),

    # --- computer science (13) ---
    ("computer science", "explain concept", "Explain, in a short passage, how a Bloom filter works using a simple analogy (such as stamped library cards or bit arrays), making clear why it guarantees an item is absent while risking tiny false positives."),
    ("computer science", "explain concept", "Explain the Byzantine Generals Problem in distributed systems and explain why independent nodes struggle to reach consensus when delayed messages or traitors can spread conflicting orders (and how fault-tolerant protocols overcome it)."),
    ("computer science", "explain concept", "Explain Diffie-Hellman public-key exchange using an accessible analogy (such as mixing paint colors), explaining how strangers establish a shared secret across a monitored public channel."),
    ("computer science", "explain concept", "Write a short piece describing the MapReduce paradigm, explaining how splitting massive datasets into independent map tasks and aggregated reductions tames distributed cluster computation."),
    ("computer science", "explain concept", "Explain automatic garbage collection in programming languages, contrasting reference counting with tracing reachable object graphs to reclaim unused memory safely (and noting latency/overhead trade-offs)."),
    ("computer science", "explain concept", "Explain consistent hashing using a circular hash ring, describing how placing both servers and keys on one ring minimizes data reshuffling when machines join or leave a cluster."),
    ("computer science", "explain concept", "Explain gradient descent using the metaphor of a blindfolded hiker descending a foggy mountain valley, noting pitfalls like local minima, saddle points, and oversized steps."),
    ("computer science", "explain concept", "Explain self-attention in transformer models to a general audience, describing how each token queries other tokens to route relevant context dynamically across a sequence."),
    ("computer science", "argue/opinion", "Discuss Eric Brewer's CAP theorem and explain why a distributed database experiencing a network partition must choose between serving stale data (availability) and refusing requests (consistency)."),
    ("computer science", "explain concept", "Explain, in a short passage, how Shor's quantum algorithm threatens classical RSA encryption, focusing on how quantum interference isolates hidden periodicities in modular arithmetic."),
    ("computer science", "explain concept", "Write a short piece describing Merkle trees, explaining how hierarchical cryptographic hashes let systems verify a single record in a massive dataset using only a logarithmic branch of proofs."),
    ("computer science", "explain concept", "Write a short explanatory piece on branch prediction and speculative execution in modern CPUs, noting both their speed gains and the side-channel security leaks they exposed."),
    ("computer science", "explain concept", "Explain Huffman coding (how assigning shorter binary codes to frequent symbols and longer codes to rare ones achieves optimal prefix-free lossless compression)."),

    # --- psychology (8) ---
    ("psychology", "explain concept", "Explain, in a short piece of prose, the Dunning-Kruger effect—why novices overestimate skill from lacking the meta-knowledge needed to spot errors, and why experts underestimate their edge."),
    ("psychology", "explain concept", "Explain the Stroop effect in a short passage and explain why naming the ink color of mismatched words (e.g., 'red' printed in blue) slows reaction via automatic reading."),
    ("psychology", "explain concept", "Write a short passage explaining the Zeigarnik effect—why interrupted or unfinished tasks keep echoing in memory and completed errands fade cleanly."),
    ("psychology", "explain concept", "Explain the misinformation effect in eyewitness memory, describing how leading questions and post-event suggestions reshape recollection into confident yet fabricated detail."),
    ("psychology", "describe/narrate", "Write a short, reflective passage describing Mihaly Csikszentmihalyi's 'flow' state—that narrow channel between boredom and anxiety where self-consciousness dissolves into effortless focus."),
    ("psychology", "explain concept", "In a short piece, explain cognitive anchoring in human judgment, using an everyday example (such as wheel-of-fortune numbers or real-estate prices) to illustrate how random anchors tether estimates."),
    ("psychology", "explain concept", "Write a short, vivid, poetic/descriptive passage explaining pareidolia (our hair-trigger tendency to see faces and intentions in clouds, tree bark, and sockets) as an evolutionary survival trade-off."),
    ("psychology", "explain concept", "In a short piece of prose, explain the spotlight effect in social psychology and explain why people routinely overestimate how sharply strangers notice an awkward remark or small blemish."),

    # --- economics (7) ---
    ("economics", "explain concept", "Explain David Ricardo's principle of comparative advantage using a clear example and explain why trade benefits both sides even when one excels at everything."),
    ("economics", "explain concept", "Explain Gresham's law ('bad money drives out good') and explain why people hoard high-purity coins and spend debased currency whenever laws fix their face value equally."),
    ("economics", "explain concept", "Explain George Akerlof's 'market for lemons' using used cars, describing how asymmetric information on hidden defects can unravel an entire market for quality goods."),
    ("economics", "explain concept", "Write a short passage explaining moral hazard in economics, explaining how shielding an actor from the downside of failure subtly shifts incentives toward riskier bets."),
    ("economics", "explain concept", "Explain the Jevons paradox and explain why making engines, lighting, or servers more energy-efficient often increases total resource consumption rather than lowering it."),
    ("economics", "explain concept", "In a short passage, explain how the Prisoner's Dilemma traps rival firms or nations in mutually destructive price wars or arms races despite shared awareness of a better cooperative outcome."),
    ("economics", "explain concept", "Explain Goodhart's law ('when a measure becomes a target, it ceases to be a good measure') using real-world examples like test scores, quotas, or citation counts."),

    # --- other (7) ---
    ("other", "describe/narrate", "Write a short reflective passage exploring acoustic ecology, describing how chronic low-frequency hum from highways and shipping lanes narrows the sensory horizon of wildlife and cities."),
    ("other", "explain concept", "Write a short passage explaining how classical typography (subtle serif brackets, optical kerning, and line measure) creates an invisible rhythm that carries readers effortlessly down a page."),
    ("other", "explain concept", "Explain why flat world maps tells a geometric lie, contrasting the navigation-friendly Mercator projection's inflated poles with equal-area compromises in a short explanatory passage."),
    ("other", "explain concept", "Write a short, vivid, poetic/descriptive passage explaining oral epic poetry (such as Homeric verse) and how meter, repetition, and stock epithets functioned as memory technology before writing."),
    ("other", "describe/narrate", "Write a reflective piece portraying historic botanical gardens as both living scientific arks and complicated monuments to global plant-hunting empires."),
    ("other", "explain concept", "Was the nineteenth-century shift from local solar noon to standardized railway time zones a triumph of coordination or a loss of natural rhythm? Discuss/argue your position."),
    ("other", "describe/narrate", "Write an evocative, literary passage about medieval palimpsests—vellum pages scraped clean and overwritten, yet still holding ghostly traces of erased ink underneath."),
]


def main() -> int:
    assert len(ITEMS) == 200, f"Expected 200 items, got {len(ITEMS)}"
    ref = pd.read_csv(REF_CSV)
    ref_lengths = ref["target_words"].to_numpy()

    rng = np.random.default_rng(42)
    base_idx = np.arange(200) % len(ref_lengths)
    rng.shuffle(base_idx)
    sampled = ref_lengths[base_idx] + rng.integers(-2, 3, size=200)
    sampled = np.clip(sampled, int(ref_lengths.min()), int(ref_lengths.max()))

    rows = []
    meta_rows = []
    for i, ((domain, task_type, core), tw) in enumerate(zip(ITEMS, sampled), start=1):
        pid = f"im{i:03d}"
        tw_int = int(tw)
        full_prompt = f"{core.strip()} Write a single paragraph of about {tw_int} words, with no title or headings."
        rows.append({"prompt_id": pid, "target_words": tw_int, "prompt": full_prompt})
        meta_rows.append({
            "prompt_id": pid,
            "target_words": tw_int,
            "domain": domain,
            "task_type": task_type,
            "core_prompt": core.strip(),
            "prompt": full_prompt,
        })

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(meta_rows).to_csv(META_CSV, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Wrote {len(rows)} prompts to {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
