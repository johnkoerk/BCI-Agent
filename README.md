# :star2: Highlights
BCI Agent is a prototype research assistant meant to automate and explain the preprocessing of EEG data. The current implementation establishes a rule-based signal processing pipeline intended to serve as the foundation for a future LLM-powered agent. This model will:
* Step through four main phases:
  * Inspection
  * Recommendation
  * Execution
  * Validation
* Implement filtering methods from a limited toolbox
* Provide a detailed log outlining steps performed and justification

# :brain: Overview

### preprocessor.py
This file extracts and calculates relevant features from the provided data. The resulting information is compiled in a user-friendly report and stored as a dictionary for further processing. 

### recommender.py
Using features derived from the previous step, this file further calculates relevant parameters to determine the agent's recommendations from its toolbox. The recommendations are then applied, and an execution log outlining the actions performed is compiled.

### validator.py
This file evaluates the effectiveness of executed recommendations by comparing the integrated PSD pre- and post-filtering to calculate a reduction percentage. The results of this validation phase will then be appended to the agent's output log and provided to the user.

# :construction: Future Development
As previously stated, the current implementation of BCI Agent is the basic foundation for a research assistant driven by LLM decision making and capable of more robust filtering procedures. Although there are no set plans for further development, potential next steps would include:
* Integrating an LLM capable of recommendations and explanations based on relevant context
* Expanding the preprocessing toolbox to support additional filtering techniques
* Polishing and expanding validation procedures to accurately evaluate signal quality
* Developing an interactive user interface for exploring signal processing pipeline
