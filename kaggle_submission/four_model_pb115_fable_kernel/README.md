# Four-model S6500 + PB115 Fable return

After the GLM-only PB115 correction, consider a Fable increase only on scored rows
where GLM ranks first and Fable ranks second. Add 0.30 times the positive
log odds of Fable against the stronger GLM sibling, capped at 2 before scaling.
It uses the same PB115 feature computation and candidate limit as the GLM-only variant.

Cached 540-row validation: GLM-only 0.7315, Fable return 0.7333 balanced
accuracy. Fable correct 16 → 17, false positives 13 → 13, GLM correct 43 → 43.
The 436-row subset excluding the LLM checkpoint selection fold moves from
0.7368 to 0.7391. No extra GLM feature passes.
