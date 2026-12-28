import copy
from contextlib import nullcontext, redirect_stdout
import datetime as dt
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import build
from update import clean as clean_metadata, human_research_source, apply_editorial_exclusions, apply_publication_date_corrections
from summarize import clean as clean_summary
from update import normalize_work, is_nsc, select_papers, relevant, parse_feed, parse_page, choose_news, parse_date, fetch, europe_pmc_candidates, merge_paper_sources, verified_fulltext_candidates, HUMAN_DATA, generate
from history import item_keys, history_keys, record_issue, load_history, save_history, assert_unseen, canonical_url
from summarize import ArticleParser, source_text, valid_chinese, summarize, apply_editorial_corrections, enrich, SummaryError

TODAY=dt.date(2026,9,16)

def paper(doi,title=None,**extra):
    title=title or 'Language models predict human cognition: '+doi
    p={'doi':doi,'title':title,'journal':'Nature Human Behaviour','publisher':'Springer Science and Business Media LLC',
       'published':'2026-07-01','citations':30,'abstract':'We model human choices using large language models.',
       'url':'https://doi.org/'+doi,'authors':'Test et al.','type':'journal-article'}
    p.update(extra);return p

class SelectionTests(unittest.TestCase):
    def test_matched_personas_require_individual_human_questionnaire_data(self):
        candidate = paper('10.1/matched','Do participant-matched LLM personas approximate human survey data?',
                          abstract='Human participants completed questionnaires. We compared individual-level responses with model predictions.')
        self.assertFalse(relevant(dict(candidate,title='A survey of participant-matched LLM personas'),1))
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(candidate,abstract='LLMs simulate human participants for individual-level questionnaire comparisons.'),1))
        self.assertFalse(relevant(dict(candidate,abstract='Human participants completed questionnaires without individual-level comparisons.'),1))

    def test_reverse_turing_comparison_requires_human_respondents(self):
        candidate = paper('10.1/reverse','Interactive reverse Turing test by large language models',
                          abstract='Model evaluators compared judgments of human participants and AI participants.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(candidate,abstract='LLMs simulate human participants and compare judgments of AI participants.'),1))
        self.assertFalse(relevant(dict(candidate,abstract='Model evaluators compared judgments of human participants only.'),1))

    def test_face_training_requires_human_perceptual_performance(self):
        candidate = paper('10.1/faces','Training humans to detect AI-generated faces',
                          abstract='A pre-post experiment measured accuracy of human participants on unseen test faces.',citations=6)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),2))
        self.assertFalse(relevant(dict(candidate,abstract='A pre-post experiment measured model accuracy on unseen test faces.'),2))
        self.assertFalse(relevant(dict(candidate,abstract='Human participants rated faces without a training experiment.'),2))

    def test_solution_bias_requires_human_strategy_comparisons(self):
        candidate = paper('10.1/bias','Additive and subtractive solution strategies in humans and GPT-4',
                          abstract='Experiments compared human participants and models on addition bias and solution efficiency.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(candidate,abstract='LLMs simulate human participants in experiments comparing addition bias and solution efficiency.'),1))
        self.assertFalse(relevant(dict(candidate,abstract='Experiments compared models on addition bias and solution efficiency.'),1))

    def test_creative_tasks_require_randomized_access_and_measured_performance(self):
        candidate = paper('10.1/creative','Generative AI adoption in human creative tasks',
                          abstract='A randomized experiment measured creative performance of human participants with and without access to ChatGPT.',citations=10)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),2))
        self.assertFalse(relevant(dict(candidate,abstract='A randomized experiment measured creative performance of models with access to ChatGPT.'),2))
        self.assertFalse(relevant(dict(candidate,abstract='Human participants reported their opinions about access to ChatGPT.'),2))

    def test_structural_priming_requires_recorded_human_reading_responses(self):
        candidate = paper('10.1/priming','Structural priming in humans and large language models',
                          abstract='We compared EEG responses from 27 human participants during sentence reading with model surprisal.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),1))
        for abstract in ('We compared simulated EEG responses with model surprisal during reading.',
                         'We compared model surprisal in reading tasks without human participants or EEG.',
                         'Human participants read sentences and reported their preferences.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_labelled_advice_requires_real_human_decisions_and_influence(self):
        candidate = paper('10.1/labelled-advice','Is AI as trustworthy as human experts? The role of advice source',
                          abstract='In a randomized experiment human participants received advice labelled as AI or human experts, '
                                   'and their weight of advice was measured.',citations=8)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),2))
        for abstract in ('LLMs simulate human participants in a randomized experiment with advice labelled as AI or human experts and weight of advice.',
                         'Human participants discussed AI and human experts without randomization.',
                         'Models evaluated the weight of advice labelled as AI in a model-only experiment.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_contextual_moderation_judgment_requires_observed_human_evaluations(self):
        candidate = paper('10.1/contextual-judgment','Multimodal large language models can make context-sensitive hate speech evaluations aligned with human judgement',
                          abstract='Conjoint experiments compared model evaluations with human judgments collected from human participants.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),1))
        for abstract in ('Conjoint experiments simulate human participants with model-generated judgments.',
                         'Human participants discussed moderation without a model comparison.',
                         'Conjoint experiments compared evaluations from different language models.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_spoken_dialogue_requires_recorded_conversations_and_human_judges(self):
        candidate = paper('10.1/spoken-dialogue','Can Large Language Models Simulate Spoken Human Conversations?',
                          abstract='The study compared transcripts of human telephone conversations and language model output, '
                                   'measured syntactic alignment, and asked human participants to distinguish the transcripts.',citations=11)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),2))
        for abstract in ('LLMs simulate human participants to distinguish transcripts of human telephone conversations and syntactic alignment.',
                         'Human participants distinguish synthetic transcripts without recorded human conversations.',
                         'LLMs measured syntactic alignment in transcripts of human telephone conversations without human ratings.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_collective_dialogue_requires_authentic_conversations_and_human_judgments(self):
        candidate = paper('10.1/collective-dialogue','The collective Turing test: large language models can generate realistic multi-user discussions',
                          abstract='Human participants identified authentic human conversations and LLM-generated discussions.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),1))
        for abstract in ('LLMs simulate human participants identifying authentic human conversations.',
                         'Human participants identified discussions from two language models.',
                         'Language models identified authentic human conversations without human raters.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_explanation_reliance_requires_measured_human_outcomes(self):
        candidate = paper('10.1/explanation-reliance','Effects of AI explanations on trust and reliance: a study in job shop scheduling',
                          abstract='In a between-subjects experiment, human participants received identical recommendations '
                                   'and their behavioural reliance and attitudinal trust were measured.',citations=6)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),2))
        for abstract in ('LLMs simulate human participants in a between-subjects experiment with identical recommendations, '
                         'behavioural reliance and attitudinal trust.',
                         'Human participants received identical recommendations in an experiment evaluating execution time.',
                         'A between-subjects experiment evaluated model-generated decisions and attitudinal trust.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_narrative_affect_requires_measured_human_ratings_and_neural_data(self):
        candidate = paper('10.1/narrative-affect','Evaluating Large Language Models as Substitutes for Human Affective Ratings in Naturalistic Paradigms',
                          abstract='We compared ratings from human participants of hedonic valence in narrative segments with LLM ratings '
                                   'and measured fMRI responses in people who heard the same narratives.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),1))
        for abstract in ('We compared LLM ratings of hedonic valence in narratives with simulated fMRI responses.',
                         'We compared model ratings of hedonic valence in narratives with model-generated human ratings.',
                         'Human participants rated narratives without neuroimaging or model predictions.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_creative_ideation_requires_actual_student_experimental_outcomes(self):
        candidate = paper('10.1/ideation','Empowering Engineering Students Through Artificial Intelligence (AI): Blended Human–AI Creative Ideation Processes With ChatGPT',
                          abstract='In a randomized controlled experiment, engineering students were human participants. '
                                   'Their ideas were peer-assessed for creativity after using ChatGPT.',citations=64)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),2))
        for abstract in ('LLMs simulate human participants who are engineering students in a randomized controlled experiment; '
                         'their ideas were peer-assessed for creativity.',
                         'Human participants discussed creativity and AI in an opinion essay.',
                         'Engineering students supplied prompts to produce model ideas for a model-only benchmark.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_speciesism_comparison_requires_observed_human_moral_responses(self):
        candidate = paper('10.1/speciesism','Large language models exhibit speciesist bias against animals',
                          abstract='We compared human participants with language models on the Speciesism Scale '
                                   'and moral dilemmas involving animals.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),1))
        for abstract in ('We compared models on the Speciesism Scale and moral dilemmas.',
                         'LLMs simulate human participants on the Speciesism Scale and moral dilemmas.',
                         'We compared human participants on unrelated cognitive tasks.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_clinician_peer_perceptions_require_a_measured_human_experiment(self):
        candidate = paper('10.1/clinicians','Peer perceptions of clinicians using generative AI in medical decision-making',
                          abstract='In a randomized experiment, practicing clinicians were human participants who '
                                   'evaluated vignettes and supplied ratings of clinical skill.',citations=33)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),2))
        for abstract in ('LLMs simulate human participants as practicing clinicians in a randomized experiment '
                         'with vignettes and ratings of clinical skill.',
                         'Human participants were practicing clinicians who discussed AI in an opinion essay.',
                         'A randomized experiment tested model ratings of clinical skill on vignettes.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_perspective_dependent_gratitude_uses_observed_human_ratings(self):
        title = 'Can large language models reproduce humans’ perspective-dependent judgements of gratitude?'
        metadata = {'DOI':'10.1/gratitude','type':'journal-article','title':[title],
                    'container-title':['Frontiers in Psychology'],'publisher':'Frontiers Media SA',
                    'published-online':{'date-parts':[[2026,7,1]]}}
        self.assertIsNotNone(normalize_work(metadata,TODAY))
        self.assertIsNone(normalize_work(dict(metadata,title=['A perspective on gratitude']),TODAY))
        candidate = paper('10.1/gratitude',title,abstract='Human participants rated helping scenarios from the '
                          'benefactor and beneficiary roles. We compared their ratings with language models.')
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Perspective']),1))
        for abstract in ('LLMs simulate human participants in helping scenarios from the benefactor and beneficiary roles.',
                         'We compared model ratings of helping scenarios from the benefactor and beneficiary roles.',
                         'Human participants rated helping scenarios without differentiating the roles.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_chatbot_social_connection_requires_observed_experimental_outcomes(self):
        candidate = paper('10.1/connection','Can humans feel connected to AI? Perceived responsiveness drives social connection with AI chatbots',
                          abstract='Two experiments compared human participants across chatbot response style conditions, '
                                   'measuring self-disclosure and interpersonal closeness.',citations=10)
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),2))
        for abstract in ('LLMs simulate human participants. Experiments compared response style, self-disclosure and interpersonal closeness.',
                         'Human participants rated the quality of synthetic conversations without self-disclosure.',
                         'Human participants discussed chatbot response style and interpersonal closeness in an opinion essay.'):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_moral_decision_bias_requires_measured_human_comparison(self):
        candidate = paper(
            '10.1/moral-bias',
            'Large language models show cognitive biases in moral decision-making',
            abstract='We compared human participants with model responses to moral dilemmas. '
                     'The experiments measured differences in omission bias and framing.',
        )
        self.assertTrue(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,publication_types=['Technical Report']),1))
        for abstract in (
            'LLMs simulate human participants to measure omission bias in moral dilemmas.',
            'We compared models on moral dilemmas and measured omission bias.',
            'We compared human participants on moral dilemmas without measuring decision biases.',
        ):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),1))

    def test_advice_warning_trial_requires_human_choices_and_influence(self):
        candidate = paper(
            '10.1/warning-trial',
            'ChatGPT warnings fail: A randomized controlled trial',
            abstract='Human participants were medical students randomly assigned to warning conditions. '
                     'The trial measured advice-taking through changes in diagnostic choices.',
            citations=11,
        )
        self.assertTrue(relevant(candidate,2))
        self.assertFalse(relevant(candidate,1))
        self.assertFalse(relevant(dict(candidate,citations=4),2))
        self.assertFalse(relevant(dict(candidate,publication_types=['Review']),2))
        for abstract in (
            'Simulated human participants from language models were medical students randomly assigned to warning conditions. '
            'The trial measured advice-taking and diagnostic choices.',
            'Human participants who were medical students rated warning text without randomization or making diagnostic choices.',
            'Human participants who were medical students randomly assigned cases to evaluate model diagnostic accuracy.',
        ):
            self.assertFalse(relevant(dict(candidate,abstract=abstract),2))

    def test_decision_evaluation_framework_requires_an_observed_trial(self):
        candidate = paper(
            '10.1/decision-trial',
            'Does AI help humans make better decisions? A statistical evaluation framework for experimental and observational studies',
            citations=5,
            abstract='A randomized controlled trial tracked observed decisions by human participants. '
                     'Algorithmic recommendations did not improve classification accuracy.',
        )
        self.assertTrue(relevant(candidate, 2))
        self.assertFalse(relevant(dict(candidate, citations=4), 2))
        self.assertFalse(relevant(dict(candidate, publication_types=['Technical Report']), 2))
        for evidence in ('randomized controlled trial', 'human participants',
                         'Algorithmic recommendations', 'classification accuracy'):
            abstract = candidate['abstract'].replace(evidence, 'model outputs')
            self.assertFalse(relevant(dict(candidate, abstract=abstract), 2))

    def test_human_ai_verification_keeps_observation_and_influence_gates(self):
        p=paper('10.1/verification','Bias in the Loop: How Humans Evaluate AI-Generated Suggestions',citations=5,
                abstract='A randomized experiment with human participants measures cognitive bias, error correction and accuracy when evaluating AI-generated suggestions.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for phrase in ('randomized experiment','human participants','cognitive bias','error correction','accuracy'):
            self.assertFalse(relevant(dict(p,abstract=p['abstract'].replace(phrase,'synthetic outputs')),2))
        self.assertFalse(relevant(dict(p,abstract=p['abstract'].replace('human participants','simulated human participants')),2))

    def test_hdsr_journal_name_does_not_make_original_experiments_reviews(self):
        raw={'type':'journal-article','DOI':'10.1162/99608f92.0e98898d','publisher':'MIT Press',
             'title':['Bias in the Loop: How Humans Evaluate AI-Generated Suggestions'],
             'container-title':['Harvard Data Science Review'],'published-online':{'date-parts':[[2026,4,30]]}}
        self.assertIsNotNone(normalize_work(raw,TODAY))
        for changed in ({'title':['AI-generated suggestions: A Review']},
                        {'type':'proceedings-article'}, {'DOI':'10.1/not-hdsr'},
                        {'publisher':'Unknown publisher'}, {'container-title':['Other Science Review']}):
            self.assertIsNone(normalize_work(dict(raw,**changed),TODAY))

    def test_metacognition_requires_observed_people_and_performance_comparison(self):
        p=paper('10.1/metacognition','AI assistance, performance and metacognition',citations=5,
                abstract='Human participants used language models for reasoning. We compared task performance and self-assessment with a no-AI group.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in ('Language models simulate human participants and compare task performance and self-assessment with a no-AI group.',
                         'Language models compare their task performance and self-assessment with a no-AI benchmark.',
                         'Human participants use language models; task performance is compared with a no-AI group.',
                         'Human participants use language models; self-assessment is compared with a no-AI group.',
                         'Human participants use language models for task performance and self-assessment.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_advice_empathy_requires_observed_writers_and_raters(self):
        p=paper('10.1/advice','Perceived humanness and empathy are dissociated in relationship advice generated by a large language model',citations=0,
                abstract='Human participants compare human writers and language models. Human raters judge empathy in their advice.')
        self.assertTrue(relevant(p,1));self.assertFalse(relevant(p,2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for phrase in ('Human participants','human writers','Human raters','compare'):
            self.assertFalse(relevant(dict(p,abstract=p['abstract'].replace(phrase,'automated systems')),1))

    def test_demographic_distortion_requires_human_experiment_and_benchmark(self):
        p=paper('10.1/demographic','Age and gender distortion in online media and large language models',citations=5,
                abstract='Machine learning analyzes images against census records. A pre-registered experiment with human participants measures hiring preferences.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for phrase in ('human participants','pre-registered experiment','census','hiring preferences','Machine learning'):
            self.assertFalse(relevant(dict(p,abstract=p['abstract'].replace(phrase,'synthetic outputs')),2))
        self.assertFalse(relevant(dict(p,abstract=p['abstract'].replace('human participants','simulated human participants')),2))

    def test_visual_categorization_keeps_real_data_and_impact_gates(self):
        p=paper('10.1/visual-category','Dynamic categorization rules alter representations in human visual cortex',citations=5,
                abstract='Human participants categorize shapes. Machine learning classifiers decode fMRI activity using cross-validation across held-out runs.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('Machine learning classifiers','Fixed rules'),
                         p['abstract'].replace('fMRI','synthetic features'),
                         p['abstract'].replace('cross-validation across held-out runs','training accuracy')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_emotion_geometry_requires_human_ratings_and_brain_data(self):
        p=paper('10.1/emotion','Multimodal large language models converge to human-like geometry of abstract emotion',citations=0,
                abstract='Models correlate with human ratings of emotion and predict fMRI activity in human participants.')
        self.assertTrue(relevant(p,1));self.assertFalse(relevant(p,2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in (p['abstract'].replace('human ratings','model ratings'),
                         p['abstract'].replace('fMRI','synthetic features')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_migration_requires_observed_population_data_and_validated_ai(self):
        p=paper('10.1/migration','Deep learning human migration',citations=5,
                abstract='Deep recurrent neural networks reconstruct migration flows from official statistics and census-based stocks, validated against held-out data.')
        self.assertTrue(relevant(p,2));self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(p,1));self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('census-based','synthetic census-based'),
                         p['abstract'].replace('official statistics','simulated official statistics'),
                         p['abstract'].replace('held-out data','training data')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_judgement_distributions_require_observed_people(self):
        p=paper('10.1/distributions','LLMs capture human judgments with better prompts',citations=0,
                abstract='Human participants report moral judgments. Models predict standard deviations and response proportions of their answers.')
        self.assertTrue(relevant(p,1));self.assertFalse(relevant(p,2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('standard deviations and response proportions','token probabilities')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_brain_to_sentence_decoder_keeps_human_and_impact_gates(self):
        p=paper('10.1/stereo-speech','Acoustic inspired brain-to-sentence decoder for language',citations=5,
                abstract='Human participants read speech aloud. Neural networks decode syllables from sEEG recordings.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('sEEG','synthetic sEEG'),
                         p['abstract'].replace('Neural networks','A fixed lookup table')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_speech_bci_requires_real_human_recordings_and_ai_decoder(self):
        p=paper('10.1/speech-bci','Real-time decoding of Chinese using brain-computer interface',citations=5,
                abstract='A human participant reads speech aloud. ECoG recordings train neural networks to decode syllables.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('human participant','simulated human participant'),
                         p['abstract'].replace('ECoG recordings','synthetic ECoG recordings'),
                         p['abstract'].replace('neural networks','a fixed lookup table')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_common_sense_requires_observed_population_beliefs(self):
        p=paper('10.1/common-sense','Commonsense knowledge in humans and large language models',
                abstract='Human participants report human judgments. We compare LLM simulated population distributions with observed human beliefs.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('human judgments','model outputs').replace('human beliefs','token scores'),
                         'LLMs score commonsense benchmarks without a human comparison.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_design_diversity_requires_observed_human_designs_and_impact(self):
        p=paper('10.1/designs','Do Large Language Models Produce Diverse Design Concepts?',citations=5,
                abstract='We compare GPT-4 outputs with human-crowdsourced solutions from human participants using diversity metrics.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('human participants','simulated human participants'),
                         p['abstract'].replace('human-crowdsourced solutions','synthetic solutions'),
                         p['abstract'].replace('diversity metrics','token accuracy')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_constituent_prediction_requires_observed_neural_evidence(self):
        p=paper('10.1/constituents','Constituent-constrained word prediction during language comprehension',citations=5,
                abstract='Human participants listened to speech during magnetoencephalography. Large language models calculate word surprisal to explain neural responses across constituent boundaries.')
        self.assertTrue(relevant(p,1));self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(dict(p,citations=4),2))
        for slot in (1,2):
            self.assertFalse(relevant(dict(p,publication_types=['Review']),slot))
            for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                             p['abstract'].replace('magnetoencephalography','model evaluation'),
                             p['abstract'].replace('word surprisal','token accuracy'),
                             p['abstract'].replace('Large language models','An acoustic model')):
                self.assertFalse(relevant(dict(p,abstract=abstract),slot))

    def test_social_support_requires_human_message_evaluations(self):
        p=paper('10.1/support','AI-mediated social support: the prospect of human-AI collaboration',citations=5,
                abstract='Human participants write support messages with GPT-4. Other human participants rate their helpfulness and authenticity.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants').replace('human participants','simulated human participants'),
                         p['abstract'].replace('helpfulness and authenticity','token accuracy'),
                         p['abstract'].replace('GPT-4','a text editor')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_internal_layers_require_human_reading_and_neural_measures(self):
        p=paper('10.1/internal','Large Language Models Are Human-Like Internally',
                abstract='Observed human data measure human sentence processing: reading times, gaze durations and N400 EEG signals. Internal layers of LLMs predict these measurements.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in (p['abstract'].replace('Observed human data','Model data').replace('EEG','model'),
                         p['abstract'].replace('Internal layers','Final outputs'),
                         p['abstract'].replace('reading times, gaze durations','token scores'),
                         p['abstract'].replace('N400','token')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_creative_diversity_requires_observed_human_comparison(self):
        p=paper('10.1/diversity','Large language models are homogeneously creative',citations=5,
                abstract='We compare human participants and LLMs on creativity tasks using semantic similarity.')
        self.assertTrue(relevant(p,2));self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('human participants','simulated human participants'),
                         p['abstract'].replace('human participants','artificial agents'),
                         p['abstract'].replace('creativity tasks','arithmetic tasks'),
                         p['abstract'].replace('semantic similarity','model accuracy')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_identity_representation_requires_observed_human_studies(self):
        p=paper('10.1/identity','Language models can misportray and flatten identity groups',
                abstract='Human studies with human participants across demographic identities evaluate LLM representations.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in (p['abstract'].replace('human participants','simulated human participants'),
                         p['abstract'].replace('human participants','artificial agents'),
                         p['abstract'].replace('Human studies','Conceptual analysis'),
                         p['abstract'].replace('demographic identities','model architectures')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_event_segmentation_requires_human_boundary_comparison(self):
        p=paper('10.1/events','Large language models can segment narrative events similarly to humans',citations=5,
                abstract='Human participants supplied human annotations of event boundaries. GPT-3 boundaries correlate with the human consensus.')
        self.assertTrue(relevant(p,1));self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(dict(p,citations=4),2))
        for slot in (1,2):
            self.assertFalse(relevant(dict(p,publication_types=['Review']),slot))
            for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                             p['abstract'].replace('human annotations','model-generated labels'),
                             p['abstract'].replace('event boundaries','token labels'),
                             p['abstract'].replace('human consensus','training targets')):
                self.assertFalse(relevant(dict(p,abstract=abstract),slot))

    def test_learning_state_requires_student_records_and_held_out_labels(self):
        p=paper('10.1/learning-state','Feedback conditioned learning state estimation with large language models',
                abstract='Human participants supplied student interaction records with human teacher annotations and held-out evaluation.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title=p['title'].replace('large language models','statistical rules')),1))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('student interaction records','artificial agent records'),
                         p['abstract'].replace('human teacher annotations','model-generated labels'),
                         p['abstract'].replace('held-out','training-set')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_writing_attitudes_requires_human_experiment_and_influence(self):
        p=paper('10.1/writing-attitudes','Biased AI writing assistants shift users attitudes on societal issues',citations=5,
                abstract='Preregistered randomized experiments with human participants use an LLM writing assistant and measure posttask attitudes.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('human participants','simulated human participants'),
                         p['abstract'].replace('human participants','artificial agents'),
                         p['abstract'].replace('randomized','observational'),
                         p['abstract'].replace('posttask attitudes','model accuracy'),
                         p['abstract'].replace('LLM','scripted')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_psychopathology_structure_requires_observed_questionnaire_data(self):
        p=paper('10.1/psychopathology','The empirical structure of psychopathology is represented in large language models',
                abstract='Human participants supplied questionnaire responses. Text embeddings predict empirical item associations.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title=p['title'].replace('large language models','lexical dictionaries')),1))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('Human participants','Artificial agents'),
                         p['abstract'].replace('questionnaire','benchmark'),
                         p['abstract'].replace('Text embeddings','Keyword counts'),
                         p['abstract'].replace('empirical item associations','model-generated scores')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_llm_trust_requires_human_advice_task_and_influence(self):
        p=paper('10.1/trust','The influence of mental state attributions on trust in large language models',citations=5,
                abstract='A preregistered experiment with human participants measures advice-taking in a decision-making task.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title=p['title'].replace('large language models','other people')),2))
        for abstract in (p['abstract'].replace('human participants','simulated human participants'),
                         p['abstract'].replace('human participants','artificial agents'),
                         p['abstract'].replace('preregistered experiment','theoretical discussion'),
                         p['abstract'].replace('advice-taking','response accuracy'),
                         p['abstract'].replace('decision-making task','model benchmark')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_intelligence_requires_human_measurements_and_validated_prediction(self):
        p=paper('10.1/intelligence','The network architecture of general intelligence in the human connectome',citations=5,
                abstract='Machine learning predicts cognitive test scores using cross-validation and observed human data from fMRI.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('observed human data from fMRI','synthetic human data'),
                         p['abstract'].replace('observed human data from fMRI','monkey data'),
                         p['abstract'].replace('cognitive test scores','image quality'),
                         p['abstract'].replace('cross-validation','in-sample fitting'),
                         p['abstract'].replace('Machine learning','Network diagrams')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_mental_status_requires_observed_therapy_and_clinical_labels(self):
        p=paper('10.1/mental-status','Large language models for mental status evaluation',
                abstract='Human participants supplied psychotherapy narratives. Expert clinicians labeled symptomatic sentences for prediction.')
        self.assertTrue(relevant(p,1))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('Human participants','Artificial agents'),
                         p['abstract'].replace('Expert clinicians','Automatic keyword rules'),
                         p['abstract'].replace('symptomatic','grammatical')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))

    def test_cortical_vision_requires_real_human_recordings_and_influence(self):
        p=paper('10.1/cortex','Convolutional architectures are cortex-aligned de novo',citations=5,
                abstract='Neural networks predict visual cortex representations using human fMRI data.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('human fMRI data','monkey neural responses'),
                         p['abstract'].replace('human fMRI data','synthetic human fMRI data'),
                         p['abstract'].replace('Neural networks','Statistical summaries'),
                         p['abstract'].replace('visual cortex representations','model accuracy')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_emotion_tests_require_observed_mental_state_comparison(self):
        p=paper('10.1/eyes','Collective intelligence on emotion recognition tests',
                abstract='We compare GPT-5 with human participants on mental state recognition using the Reading the Mind in the Eyes Test.')
        self.assertTrue(relevant(p,1))
        for abstract in (p['abstract'].replace('human participants','synthetic labels'),
                         p['abstract'].replace('human participants','simulated human participants'),
                         p['abstract'].replace('mental state recognition','image naming'),
                         p['abstract'].replace('GPT-5','a statistical baseline')):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))

    def test_dependency_scale_requires_human_validation_and_influence(self):
        p=paper('10.1/dependency','A Scale of Dependencies on Large Language Models',citations=5,
                abstract='Human participants completed a questionnaire; exploratory and confirmatory factor analyses validated two dimensions of dependency.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('Human participants','Simulated human participants'),
                         p['abstract'].replace('Human participants','Artificial agents'),
                         p['abstract'].replace('factor analyses','model comparisons')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_generative_ai_reliance_scale_requires_empirical_validation(self):
        p = paper('10.1/reliance', 'Measuring students’ reliance on generative AI: Scale development and validation',
                  citations=5, abstract='Human participants completed a questionnaire after using generative AI. '
                  'Exploratory and confirmatory factor analyses validated reliance measures.')
        self.assertTrue(relevant(p, 2))
        self.assertFalse(relevant(p, 1))
        self.assertFalse(relevant(dict(p, citations=4), 2))
        self.assertFalse(relevant(dict(p, publication_types=['Technical Report']), 2))
        for original, replacement in [('Human participants', 'Simulated human participants'),
                                      ('questionnaire', 'model benchmark'),
                                      ('factor analyses', 'language analysis')]:
            self.assertFalse(relevant(dict(p, abstract=p['abstract'].replace(original, replacement)), 2))

    def test_verbal_decision_reasons_require_actual_human_choices(self):
        p = paper('10.1/verbal-decisions', 'Large language models identify decision reasons in verbal reports',
                  citations=0, abstract='Human participants provided free-text verbal reports. '
                  'Choices implied by classified reports agreed with their actual choices.')
        self.assertTrue(relevant(p, 1))
        self.assertFalse(relevant(dict(p, publication_types=['Technical Report']), 1))
        for original, replacement in [('Human participants', 'Simulated human participants'),
                                      ('free-text verbal reports', 'model outputs'),
                                      ('actual choices', 'synthetic labels')]:
            self.assertFalse(relevant(dict(p, abstract=p['abstract'].replace(original, replacement)), 1))

    def test_facial_emotions_require_observed_human_comparison(self):
        p=paper('10.1/facial','Large language models identifying human facial emotions',
                abstract='We compare model responses with human ratings and ground-truth labels for facial expressions.')
        self.assertTrue(relevant(p,1))
        for abstract in (p['abstract'].replace('human ratings','synthetic labels'),
                         p['abstract'].replace('ground-truth labels','image descriptions'),
                         'Large language models simulate human participants and compare ground-truth labels.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))

    def test_rule_learning_requires_observed_humans_and_ai(self):
        p=paper('10.1/rules','Data distribution during learning in humans and transformer networks',citations=5,
                abstract='Human participants and transformer networks perform rule learning with a manipulated training distribution. We test in-context generalization and in-weights memory.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('Human participants','Synthetic agents'),
                         p['abstract'].replace('in-context generalization and in-weights memory','model training speed')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_public_opinion_requires_observed_survey_comparison(self):
        p=paper('10.1/opinion','Public opinion surveys with large language models',
                abstract='We evaluate large language model response distributions against survey data from human respondents.')
        self.assertTrue(relevant(p,1))
        for abstract in ('We evaluate large language model response distributions from synthetic agents.',
                         'Large language models simulate human respondents and compare response distributions.',
                         'Human respondents rate the fluency of large language model text.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))

    def test_memory_capacity_requires_human_connectomes_and_ai(self):
        p=paper('10.1/memory','Computational memory capacity predicts aging and cognitive decline',citations=5,
                abstract='Reservoir computing uses recurrent neural networks built from brain anatomical connectivity data from human participants.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('human participants','simulated agents'),
                         p['abstract'].replace('brain anatomical connectivity','synthetic graph'),
                         p['abstract'].replace('recurrent neural networks','statistical scores')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_linguistic_diversity_requires_observed_trait_comparison(self):
        p=paper('10.1/writing','Linguistic diversity in the age of large language models',citations=5,
                abstract='Human participants supplied human-authored texts and personality measures. We compare paired author-attribute predictions for original and large language model rewritten texts.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (p['abstract'].replace('Human participants','Simulated agents'),
                         p['abstract'].replace('Human participants supplied','Language models simulate human participants supplying'),
                         p['abstract'].replace('paired author-attribute predictions','paired readability scores'),
                         p['abstract'].replace('personality measures','generic task labels')):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_visual_search_requires_human_error_comparison(self):
        p=paper('10.1/search','Visual search in humans and multimodal large language models',
                abstract='We compare error rates from human participants and multimodal large language models across visual search tasks.')
        self.assertTrue(relevant(p,1))
        for abstract in ('We compare error rates of language models on synthetic visual search tasks.',
                         'Language models simulate human participants and compare error rates.',
                         'Human participants annotate objects for a language model.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Visual search in humans and neural networks',abstract=p['abstract'].replace('large language models','neural networks')),1))

    def test_cognitive_flexibility_requires_observed_humans_and_ai(self):
        p=paper('10.1/flexibility','Abstract rule learning promotes cognitive flexibility across species',citations=5,
                abstract='Computational models of reinforcement learning explain cognitive flexibility in human participants and rats.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in ('Computational models explain cognitive flexibility in rats.',
                         'Computational models simulate human participants learning cognitive strategies.',
                         'Human participants and rats learn rules without any computational analysis.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_visual_cognition_requires_observed_social_judgment_comparison(self):
        p=paper('10.1/visual','Visual cognition in multimodal large language models',
                abstract='We compare language models with human ratings from human participants in intuitive psychology tasks about preferences.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Visual cognition in neural networks',abstract=p['abstract'].replace('language models','neural networks')),1))
        for abstract in ('Language models simulate human participants in intuitive psychology tasks about preferences.',
                         'We compare language models in intuitive psychology tasks about preferences.',
                         'We compare language models with human ratings from human participants in object detection tasks.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_human_confidence_requires_experiment_and_influence(self):
        p=paper('10.1/confidence','What large language models know and what people think they know',citations=5,
                abstract='Experiments with human participants compare human confidence, calibration and discrimination of correct language model answers.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in ('Experiments compare language model confidence calibration and discrimination.',
                         'Experiments simulate human participants and their human confidence, calibration and discrimination with language models.',
                         'Human participants answer questions about language models in experiments.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_social_decision_prediction_requires_human_data_and_llm(self):
        p=paper('10.1/socialdecisions','Language models predict human social decisions',
                abstract='We compare GPT-4 predictions with recorded choices from human participants.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Predicting human social decisions',abstract=p['abstract'].replace('GPT-4','heuristic')),1))
        for abstract in ('Language models simulate human participants making decisions.',
                         'We compare language models predicting synthetic decisions.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_human_generalization_requires_rl_experiments_and_influence(self):
        p=paper('10.1/generalization','Humans learn generalizable representations through efficient coding',citations=5,
                abstract='We compare reinforcement learning computational models against human participants in two generalization experiments.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in ('We compare reinforcement learning computational models in two experiments.',
                         'Computational models simulate human participants in two reinforcement learning experiments.',
                         'Human participants annotate an unrelated computational model benchmark.',
                         'This review compares human participants and reinforcement learning computational models in two experiments.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_therapist_alignment_requires_observed_transcript_comparison(self):
        p=paper('10.1/therapy','Alignment of language model responses with human therapists',
                abstract='We compare recorded human responses from therapist transcripts with GPT-4o outputs based on conversation context.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Alignment of responses with human therapists',abstract=p['abstract'].replace('GPT-4o','scripted')),1))
        for abstract in ('We compare transcripts from simulated human participants with GPT-4o outputs based on conversation context.',
                         'Human participants annotate an unrelated language model benchmark.',
                         'We compare GPT-4o outputs with synthetic therapist transcripts based on conversation context.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_medical_student_decisions_require_real_human_experiment(self):
        p=paper('10.1/education','Language models improve clinical decision making of medical students',
                abstract='Human participants were randomly assigned to feedback conditions using ChatGPT, and raters evaluated human decisions.',citations=5)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in ('Language models simulate human participants making human decisions.',
                         'Human participants rate an unrelated model benchmark.',
                         'This review examines human participants randomly assigned to feedback conditions to evaluate human decisions.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_cognitive_speech_requires_observed_people_and_predictive_features(self):
        p=paper('10.1/speech','Cognitive decline detection with large language models',
                abstract='We extract features from speech recordings of human participants to predict cognitive scores using GPT-4o.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Cognitive decline detection',abstract=p['abstract'].replace('GPT-4o','word counts')),1))
        for abstract in ('We extract features from simulated human participants and speech recordings to predict cognitive scores using GPT-4o.',
                         'We extract features from speech recordings to predict cognitive scores using GPT-4o.',
                         'Human participants annotate an unrelated language-model benchmark.',
                         'We generate clinical reports based on model outputs and extract features from speech recordings of human participants to predict cognitive scores.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_human_wellbeing_spellings_keep_observation_ai_and_influence_gates(self):
        for spelling in ('wellbeing','well-being','well being'):
            p=paper('10.1/wellbeing','Machine learning in the prediction of human '+spelling,
                    abstract='Human respondents reported life satisfaction in surveys; tree-based machine learning predicts their wellbeing.',citations=5)
            self.assertTrue(relevant(p,2))
            self.assertFalse(relevant(p,1))
            self.assertFalse(relevant(dict(p,citations=4),2))
            self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
            self.assertFalse(relevant(dict(p,title='Prediction of human '+spelling,abstract='Human respondents reported life satisfaction in surveys.'),2))
            self.assertFalse(relevant(dict(p,abstract='Machine learning simulates human respondents reporting life satisfaction.'),2))
            self.assertFalse(relevant(dict(p,abstract='Machine learning predicts model-generated wellbeing without observations from people.'),2))

    def test_story_assessment_requires_observed_human_ratings_and_llm(self):
        p=paper('10.1/story','Language models assess main concepts in story retelling',
                abstract='We compare model scores with human ratings of stories retold by human participants with aphasia.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Assessing main concepts in story retelling'),1))
        for abstract in ('Language models simulate human participants retelling stories.',
                         'We compare main concept scores in model-generated stories.',
                         'Human participants annotate an unrelated language-model benchmark.',
                         'This review compares language models with human ratings of story retelling.',
                         'We generate clinical reports based on model outputs and compare them with human ratings.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_color_concepts_require_observed_human_ratings_and_llm_estimation(self):
        p=paper('10.1/color','Language models estimate human color–concept associations',
                abstract='We estimate color associations with GPT-4 and compare them with human ratings.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Estimating human color–concept associations',abstract='We estimate associations from human ratings using word counts.'),1))
        for abstract in ('Language models estimate associations without observations from people.',
                         'Language models estimate associations by simulating human participants.',
                         'Human participants annotate model color naming errors.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_social_game_reactions_require_human_experiment_and_influence(self):
        p=paper('10.1/socialgames','Reactions to language models in social interactions',citations=10,
                abstract='Human participants joined a preregistered online experiment using economic two-player games to measure trust and cooperation.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Reactions in social interactions'),2))
        for abstract in ('Language models simulate human participants in a preregistered online experiment using economic games measuring trust and cooperation.',
                         'Human participants annotate a language-model trust benchmark.',
                         'This review describes a preregistered experiment with human participants in economic games measuring trust and cooperation.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_divergent_creativity_requires_observed_human_task_comparison(self):
        p=paper('10.1/creativity','Divergent creativity in humans and large language models',citations=27,
                abstract='We compare human participants with language models on the divergent association task, scoring semantic divergence.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Divergent creativity in humans',abstract=p['abstract'].replace('language models','word lists')),2))
        for abstract in ('Language models simulate human participants and compare semantic divergence on the divergent association task.',
                         'We compare language models on the divergent association task, scoring semantic divergence.',
                         'We compare human participants with models on an unrelated annotation task.',
                         'This review compares human participants with language models on the divergent association task, scoring semantic divergence.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_word_prediction_requires_human_comparison_and_language_model(self):
        p=paper('10.1/cloze','Core vocabulary and human word prediction in large language models',
                abstract='We compare word predictions from BERT with responses from human participants in sentence completion experiments.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Core vocabulary and human word prediction'),1))
        self.assertFalse(relevant(dict(p,abstract='Language models simulate human participants in word prediction.'),1))
        self.assertFalse(relevant(dict(p,abstract='We compare language models on synthetic sentence completion benchmarks.'),1))

    def test_teamwork_requires_observed_randomized_performance_and_emotion(self):
        p=paper('10.1/teamwork','Generative AI and teamwork',citations=19,
                abstract='Human participants were randomly assigned in a field experiment; we measured performance and self-reported emotional responses.')
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Teamwork'),2))
        for abstract in ('AI simulates human participants randomly assigned in a field experiment with performance and self-reported emotional responses.',
                         'Human participants annotate an AI teamwork benchmark.',
                         'Human participants join an observational field experiment with performance and self-reported emotional responses.',
                         'Human participants were randomly assigned in a field experiment measuring model performance only.',
                         'This review examines human participants randomly assigned in a field experiment with performance and self-reported emotional responses.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_implicit_bias_requires_human_response_time_comparison(self):
        p=paper('10.1/iat','Modelling implicit bias: a comparison of language models',
                abstract='We compare large language models with response times from human participants in an implicit association test.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Modelling implicit bias',abstract=p['abstract'].replace('large language models','word counts')),1))
        for abstract in ('Language models simulate human participants in an implicit association test and compare response times.',
                         'Language models compare gendered words without human response time data.',
                         'Human participants annotate language model bias; we compare annotation counts.',
                         'This review compares human participants and their response times in an implicit association test.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_feedback_bias_requires_observed_student_rating_conditions(self):
        p=paper('10.1/feedback','Student biases towards human and AI-generated feedback',
                abstract='Human participants evaluate feedback in a within-subject design, first in a blind condition and then an informed condition.',citations=29)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Student biases towards human-generated feedback'),2))
        for abstract in ('AI simulates human participants who evaluate feedback in a within-subject blind condition and informed condition.',
                         'Human participants annotate feedback for model training.',
                         'Human participants evaluate feedback only in a blind condition.',
                         'This review examines human participants who evaluate feedback in within-subject blind condition and informed condition.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_face_bias_requires_observed_human_rating_comparison(self):
        p=paper('10.1/faces','Like humans, language models demonstrate face-to-character biases',
                abstract='We compare language model judgements with observed human ratings of competence and trustworthiness from human participants.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Face-to-character biases',abstract=p['abstract'].replace('language model','statistical')),1))
        for abstract in ('Language models simulate human participants and compare synthetic competence ratings.',
                         'Language models judge competence and trustworthiness without human comparison data.',
                         'Human participants annotate photos; language models compare image quality.',
                         'This review compares human ratings of competence with language model outputs.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_poetry_requires_human_authorship_and_aesthetic_experiment(self):
        p=paper('10.1/poetry','AI-generated poetry and human-written poetry',
                abstract='Human participants were randomly assigned to authorship labels and gave aesthetic ratings of poems.',citations=100)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Poetry and human-written verse'),2))
        for abstract in ('AI simulates human participants randomly assigned to authorship labels and aesthetic ratings.',
                         'Human participants annotate poems for a randomized AI benchmark.',
                         'Human participants give aesthetic ratings and authorship guesses in an observational study.',
                         'This review examines human participants randomly assigned authorship labels and aesthetic ratings.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_loneliness_requires_observed_randomized_human_outcomes(self):
        p=paper('10.1/loneliness','AI Companions Reduce Loneliness',
                abstract='Human participants were randomly assigned to an AI companion or control; we measured self-reported loneliness.',citations=187)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Companions Reduce Loneliness',abstract=p['abstract'].replace('AI companion','journal')),2))
        for abstract in ('LLMs simulate human participants randomly assigned to report loneliness ratings.',
                         'Human participants annotate chatbot conversations in a randomized benchmark.',
                         'Human participants provided self-reported loneliness in an observational poll.',
                         'This review discusses human participants randomly assigned to report loneliness ratings.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_narrative_metrics_require_observed_human_validation(self):
        p=paper('10.1/narrative','LLM-derived narrative metrics: cognitive constructs',
                abstract='We evaluate interviews from human participants, correlating model scores with validated self-report questionnaires.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Narrative metrics: cognitive constructs'),1))
        for abstract in ('LLMs simulate human participants with interviews and validated questionnaires.',
                         'Human participants provide interviews but only model classification accuracy is measured.',
                         'LLMs generate clinical summaries based on model outputs for human participants; scores correlate with questionnaires.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_decision_support_requires_observed_randomized_human_choices(self):
        p=paper('10.1/decisions','Reliability of LLMs as medical assistants for the general public',
                abstract='Human participants were randomly assigned to use an LLM or usual sources when choosing a course of action.',citations=117)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Reliability of medical assistants for the general public',abstract=p['abstract'].replace('an LLM','a handbook')),2))
        for abstract in ('LLMs simulate human participants randomly assigned to choose a course of action.',
                         'Human participants annotate medical benchmark questions for randomized model testing.',
                         'Human participants choose a course of action without an experimental intervention.',
                         'This review covers human participants randomly assigned to choose a course of action.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_wellbeing_assessment_requires_observed_ratings_and_llm(self):
        p=paper('10.1/wellbeing','Language-based assessments for experienced well-being',
                abstract='Large language models predict self-report ratings from essays by human participants.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in ('Language models simulate human participants and their ratings.',
                         'Language models rate their own subjective well-being.',
                         'Human participants provide self-report ratings using traditional statistics.',
                         'Human participants provide essays; large language models classify topics.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_learning_depth_requires_human_experiment_knowledge_and_influence(self):
        p=paper('10.1/depth','Effects of large language models versus web search on depth of learning',
                abstract='Human participants were randomly assigned to use different search tools; we measured knowledge and advice quality.',citations=52)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Web search and depth of learning'),2))
        for abstract in ('LLMs simulate human participants randomly assigned to knowledge tasks.',
                         'Human participants answer a knowledge survey about LLMs.',
                         'Human participants were randomly assigned to label model training data.',
                         'This review examines knowledge in randomized experiments with human participants.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_lexical_organization_requires_human_comparison_and_llm(self):
        p=paper('10.1/lexical','Lexical organization in humans and large language models',
                abstract='We compare lexical networks from observed human participants with ChatGPT outputs.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,title='Lexical organization in large language models'),1))
        self.assertFalse(relevant(dict(p,title='Lexical organization in humans',abstract='Human participants produce word lists.'),1))
        for abstract in ('Models simulate human participants producing words.',
                         'Language models generate word lists without comparison data.',
                         'This review compares human participants and language models.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))

    def test_learning_requires_observed_student_experiment_and_influence(self):
        p=paper('10.1/learning','Generative AI can affect learning',
                abstract='A randomized field experiment with human participants measures students on unassisted exams after AI tutoring.',citations=331)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Tutoring can affect learning',abstract=p['abstract'].replace('AI','human')),2))
        for abstract in ('AI simulates human participants in a randomized student exam experiment.',
                         'AI scores on exams and discusses students.',
                         'Human participants annotate a randomized AI benchmark dataset.',
                         'This review describes a randomized field experiment with human participants on student exams.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_moral_estimation_requires_observed_values_and_llm(self):
        p=paper('10.1/moral','Moral stereotyping in large language models',
                abstract='We estimate country-level moral values and compare them with survey responses from human participants.')
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,title='Moral stereotyping in computer vision'),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        for abstract in ('Language models estimate moral values of simulated human participants.',
                         'Language models estimate moral values in synthetic societies.',
                         'Human participants rate language models for politeness.',
                         'Human participants report moral values; we measure model toxicity.',
                         'This conceptual framework predicts moral values of human participants.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_conversational_persuasion_requires_human_data_ai_and_influence(self):
        p=paper('10.1/dialogue','On the conversational persuasiveness of GPT-4',
                abstract='We randomly assigned human participants to short debates and measured changes in agreement.',citations=150)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Conversational persuasiveness of human speakers'),2))
        for abstract in ('Language models simulate human participants for debates.',
                         'Language models score persuasive dialogue on text benchmarks.',
                         'This review discusses human participants and persuasion.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_empathic_judging_requires_observed_humans_and_llm(self):
        p=paper('10.1/empathic','When large language models are reliable for judging empathic communication',
                abstract='We compare model annotations with human ratings from expert participants on real conversations.',citations=16)
        self.assertTrue(relevant(p,1))
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,title='Judging empathic communication with computer vision'),1))
        for slot in (1,2):
            self.assertFalse(relevant(dict(p,publication_types=['Review']),slot))
            for abstract in ('Language models simulate human participants and judge empathic communication.',
                             'Models rate synthetic dialogue without human comparison data.',
                             'This conceptual framework proposes judging human ratings with models.'):
                self.assertFalse(relevant(dict(p,abstract=abstract),slot))

    def test_emotion_tests_require_empirical_human_validation_and_influence(self):
        p=paper('10.1/emotion-tests','Large language models solve and create emotional intelligence tests',
                abstract='We administered original and AI-generated tests to human participants and assessed psychometric validity.',citations=48)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Creating emotional intelligence tests',abstract='Human participants completed psychometric validation of tests written by experts.'),2))
        for abstract in ('Language models simulate human participants for psychometric validation.',
                         'Language models score well on emotional intelligence tests.',
                         'Human participants use AI tests and rate their enjoyment.',
                         'This review compares human participants and AI psychometric tests.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_language_prediction_needs_observed_humans_and_llm_for_first_slot(self):
        p=paper('10.1/language','Attention drives human-AI alignment in multimodal language prediction',
                abstract='We compare large language models with ratings from human participants and recorded gaze.',citations=0)
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(p,2))
        self.assertTrue(relevant(dict(p,citations=5),2))
        self.assertFalse(relevant(dict(p,abstract='Neural networks predict human ratings.'),1))
        self.assertFalse(relevant(dict(p,title='Attention drives AI alignment in multimodal language prediction'),1))
        for slot in (1,2):
            for abstract in ('Language models simulate human participants and predict words.',
                             'Language models predict words in text benchmarks.',
                             'This conceptual framework compares language models with human ratings.'):
                self.assertFalse(relevant(dict(p,abstract=abstract,citations=5),slot))
            self.assertFalse(relevant(dict(p,publication_types=['Review'],citations=5),slot))

    def test_persuasion_needs_human_experiment_ai_and_influence(self):
        p=paper('10.1/persuasion','Persuading voters using human-artificial intelligence dialogues',
                abstract='We randomly assigned human participants to conversations with large language models and measured candidate attitudes.',citations=46)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Persuading voters using human dialogues',abstract='We observed human participants talking to other people.'),2))
        self.assertFalse(relevant(dict(p,title='Persuading agents using artificial intelligence dialogues'),2))
        for abstract in ('Language models simulate human participants and measure candidate attitudes.',
                         'Language models could persuade voters in future human interactions.',
                         'This review discusses AI persuasion of human participants.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_interpersonal_closeness_needs_observed_humans_and_influence(self):
        p=paper('10.1/closeness','AI outperforms humans in establishing interpersonal closeness',
                abstract='We compare responses from human participants interacting with pre-generated large language model answers.',citations=17)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Robots establish interpersonal closeness with AI'),2))
        self.assertFalse(relevant(dict(p,title='Humans establish interpersonal closeness',abstract='Human participants rate responses from other people.'),2))
        for abstract in ('Language models simulate human participants and establish interpersonal closeness.',
                         'AI may improve interpersonal closeness in future human interactions.',
                         'This conceptual framework discusses human participants and artificial intelligence.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_human_affect_models_require_observed_data_and_keep_influence_threshold(self):
        for title in ('Simulating human well-being with large language models',
                      'Large language models rate human happiness higher than humans do'):
            p=paper('10.1/affect',title,
                    abstract='Large language models predict self-reports from observed human respondents, compared with survey data.',citations=12)
            self.assertTrue(relevant(p,1))
            self.assertTrue(relevant(p,2))
            self.assertFalse(relevant(dict(p,citations=4),2))
            non_llm_title=title.replace('large language models','neural networks').replace('Large language models','Neural networks')
            self.assertFalse(relevant(dict(p,title=non_llm_title,abstract='Machine learning predicts human ratings.'),1))
            for slot in (1,2):
                self.assertFalse(relevant(dict(p,publication_types=['Review']),slot))
                for abstract in ('Language models simulate human participants and estimate their well-being.',
                                 'Language models may improve human well-being in future work.'):
                    self.assertFalse(relevant(dict(p,abstract=abstract),slot))

    def test_turing_comparisons_need_humans_and_language_models_for_first_slot(self):
        p=paper('10.1/turing','Turing-like tests for language and vision compare humans and AI',
                abstract='We model human language behaviour with large language models and compare responses from human participants.',citations=0)
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(p,2))
        self.assertTrue(relevant(dict(p,citations=5),2))
        for abstract in ('Neural networks classify images from human participants.',
                         'Language models simulate human participants without observed comparison data.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
        self.assertFalse(relevant(dict(p,title='Turing-like tests compare robots and AI'),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))

    def test_empirical_human_concepts_require_observed_data_and_keep_influence_gate(self):
        p=paper('10.1/concepts',
                'Revealing emergent human-like conceptual representations from language prediction',
                abstract='Large language models derive concept representations, compared with human ratings and fMRI recordings.',citations=12)
        self.assertTrue(relevant(p,1))
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,abstract='Neural networks are compared with human ratings.'),1))
        for slot in (1,2):
            self.assertFalse(relevant(dict(p,publication_types=['Review']),slot))
            for abstract in ('Language models may explain human-like concepts in future work.',
                             'Language models simulate human participants to derive concept representations.',
                             'This conceptual framework compares language models with human ratings.'):
                self.assertFalse(relevant(dict(p,abstract=abstract),slot))
        self.assertFalse(relevant(dict(p,title='A framework for human-like conceptual representations'),2))

    def test_human_communication_requires_observed_comparison_and_llm(self):
        p=paper('10.1/communication',
                'AI-generated language differs from human communication',
                abstract='We model human behaviour using large language models and compare outputs with observed human responses in online conversations.',citations=0)
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='AI-generated language differs from robot communication'),1))
        for abstract in ('Neural networks predict human responses and human behaviour.',
                         'Language models may explain human communication in future work.',
                         'Language models simulate human participants in online conversations.',
                         'A simulated society of AI chatbots models human behaviour.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_conversation_dynamics_requires_human_data_and_language_model(self):
        p=paper('10.1/conversation','Natural language processing models reveal neural dynamics of human conversation',
                abstract='We compare GPT-2 language model embeddings with recordings from human participants during conversation.',citations=31)
        self.assertTrue(relevant(p,1))
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='Neural dynamics of robot conversation'),1))
        self.assertFalse(relevant(dict(p,abstract='We compare deep neural networks with human participants.'),1))
        for abstract in ('Language models might explain conversation in future work.',
                         'Language models simulate human participants in conversations.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_visual_development_requires_observed_human_comparison(self):
        p=paper('10.1/development','Adopting a human developmental visual diet yields robust and shape-based AI vision',
                abstract='Deep neural networks are compared with recognition data from 20 human participants.',citations=10)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Adopting a human developmental visual diet',abstract='Recognition data from human participants are collected.'),2))
        for abstract in ('AI models develop robust vision without comparison to observed people.',
                         'AI models simulate human participants to generate recognition data.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_visual_processing_requires_observed_humans_ai_and_influence(self):
        p=paper('10.1/motion','Machine learning modelling for multi-order human visual motion processing',
                abstract='We compare model predictions with motion estimates measured in human participants.',citations=13)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Machine learning modelling for robot visual motion processing'),2))
        self.assertFalse(relevant(dict(p,title='Multi-order human visual motion processing'),2))
        for abstract in ('Machine learning could explain human visual processing in future studies.',
                         'Machine learning is used to simulate human participants in visual motion tasks.',
                         'Machine learning predicts mouse responses to visual motion.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_collected_human_benchmarks_require_observed_data(self):
        self.assertTrue(human_research_source('We compare five LLMs with a newly gathered adult human benchmark.'))
        self.assertTrue(human_research_source('We evaluate predictions against a newly collected human benchmark.'))
        for text in ('We propose a human benchmark for future work.',
                     'We generate a synthetic adult human benchmark.',
                     'We compare models with an adult human benchmark.',
                     'We use language models as test subjects in a newly gathered adult human benchmark.',
                     'A simulated society of AI agents provides a newly gathered adult human benchmark.'):
            self.assertFalse(human_research_source(text))

    def test_representational_alignment_requires_human_cognition_and_influence(self):
        p=paper('10.1/alignment',
                'Dimensions underlying the representational alignment of deep neural networks with humans',
                abstract='We compare deep neural networks with human participants and their visual representations to model human cognition.',citations=5)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='Dimensions underlying the representational alignment of deep neural networks with robots'),2))
        for abstract in ('Deep neural networks learn visual representations that could inform human cognition.',
                         'Deep neural networks compare human participants using genetic variants in DNA.',
                         'Deep neural networks simulate human participants to study visual representations and human cognition.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_social_reaction_prediction_requires_llms_and_observed_people(self):
        p=paper('10.1/reactions',
                'Persona-prompted LLM agents predict human social media reactions',
                abstract='We compare predictions from large language models with reactions collected from 1,511 participants.',citations=0)
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(relevant(dict(p,title='LLM agents predict bot social media reactions'),1))
        self.assertFalse(relevant(dict(p,title='Neural agents predict human social media reactions',abstract='We compare neural network predictions with 1,511 participants.'),1))
        for abstract in ('Large language models might predict human reactions in future studies.',
                         'Large language models simulate human participants to generate reactions.',
                         'We build a simulated society of AI agents and collect participant reactions.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),1))

    def test_human_judgements_require_observed_data_ai_and_influence(self):
        p=paper('10.1/judgements','How human–AI feedback loops alter human perceptual, emotional and social judgements',
                abstract='Experiments with 1,401 participants compare human judgements after interacting with artificial intelligence.',citations=272)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertTrue(relevant(dict(p,title='How artificial intelligence changes human moral judgments'),2))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        self.assertFalse(relevant(dict(p,title='AI feedback loops alter robot judgements'),2))
        self.assertFalse(relevant(dict(p,title='Human social judgements',abstract='We compare participants in a behavioural experiment.'),2))
        for abstract in ('Artificial intelligence may affect human judgements in future.',
                         'Artificial intelligence is used to simulate human participants to predict social judgements.',
                         'Artificial intelligence learns mouse responses to reward.'):
            self.assertFalse(relevant(dict(p,abstract=abstract),2))

    def test_social_norm_estimation_keeps_human_and_influence_gates(self):
        p=paper('10.1/norms','Large language models outperform humans at estimating society’s everyday norms',
                abstract='Models estimate social norms from a human ratings dataset and compare predictions with 320 human participants.',citations=0)
        self.assertTrue(relevant(p,1))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(p,2))
        self.assertFalse(relevant(dict(p,title='Large language models generate everyday norms for artificial agents'),1))
        self.assertFalse(relevant(dict(p,title='Humans estimate everyday norms',abstract='We analyze human ratings.'),1))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),1))
        self.assertFalse(human_research_source('Large language models simulate human participants to estimate social norms.'))

    def test_cognitive_strategies_without_human_in_title_need_observed_data(self):
        p=paper('10.1/strategies','Discovering cognitive strategies with tiny recurrent neural networks',
                abstract='We fit recurrent neural networks to human data from participants in reward-learning tasks.',citations=50)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
        for abstract in (
            'We fit neural networks to mouse choices in reward-learning tasks.',
            'We use neural networks to simulate human participants and predict human cognition.',
            'Neural networks may help explain human cognition in future studies.',
            'We compare human participants with a Bayesian inference rule.'):
            self.assertFalse(relevant(dict(p,title='Discovering cognitive strategies',abstract=abstract),2))
        self.assertFalse(relevant(dict(p,abstract='Neural networks simulate human participants in a reward task.'),2))

    def test_emotion_structure_and_continual_learning_keep_human_research_gates(self):
        emotion=paper('10.1/emotion',
                'Correspondence of emotion structures between humans and multimodal LLMs',
                abstract='We predict human emotions with large language models and compare estimates with ratings from human participants.',citations=2)
        learning=paper('10.1/learning',
                'Humans and neural networks show transfer and interference during continual learning',
                abstract='We study human cognition by comparing neural networks with participants learning sequential tasks.',citations=5)
        self.assertTrue(relevant(emotion,1))
        self.assertFalse(relevant(emotion,2))
        self.assertTrue(relevant(learning,2))
        self.assertFalse(relevant(learning,1))
        self.assertFalse(relevant(dict(learning,citations=4),2))
        self.assertFalse(relevant(dict(learning,title='Human memory during continual learning',abstract='We describe human cognition using biological neural networks.'),2))
        for p in (emotion,learning):
            self.assertTrue(human_research_source(p['abstract']))
            self.assertFalse(relevant(dict(p,title=p['title'].replace('humans','robots').replace('Humans','Robots')),1))
            self.assertFalse(relevant(dict(p,title=p['title'].replace('humans','robots').replace('Humans','Robots')),2))
        self.assertFalse(human_research_source('We simulate human participants to predict emotion structures.'))

    def test_economic_preferences_need_llms_and_observed_human_data(self):
        p=paper('10.1/economic',
                'Simulated responses from large language models are weak proxies for human economic preferences across 74 countries',
                abstract='We compare model responses with survey data from human respondents.',citations=0)
        self.assertTrue(relevant(p,1))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(p,2))
        self.assertFalse(human_research_source('We simulate human respondents to estimate economic preferences.'))
        self.assertFalse(relevant(dict(p,title='Measuring human economic preferences',abstract='A survey of respondents.'),1))
        self.assertFalse(relevant(dict(p,title='Large language models simulate economic preferences',abstract='We model human economic preferences.'),1))

    def test_compositional_language_comparison_preserves_ai_and_citation_gates(self):
        p=paper('10.1/compositional',
                'Deep neural networks and humans both benefit from compositional language structure',
                abstract='Neural networks learn artificial languages and are compared with existing data from human participants.',citations=5)
        self.assertTrue(relevant(p,2))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(p,1))  # Neural networks alone do not imply LLMs.
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,title='Neural networks benefit from compositional language structure'),2))
        self.assertFalse(relevant(dict(p,title='Humans benefit from compositional language structure',abstract='Participants learn languages.'),2))
        self.assertFalse(human_research_source('Neural networks learn artificial languages with compositional language structure.'))

    def test_verified_fulltext_discovery_keeps_live_metadata_and_evidence_gates(self):
        doi='10.1234/human-memory'
        title='A neuronal code for memory in the human hippocampus'
        notes=('Authors use a deep neural network to model human memory and compare image features with recordings from patients. '
               'They find that neural activity relates to visual representations and subsequent recognition, using independent images for validation. '
               'This is evidence about human cognition, not proof that human brains implement the artificial network.')
        entry={'doi':doi,'title':title,'source':'https://publisher.example/article',
               'checked_on':'2026-10-12','notes':notes,'discover':True}
        work={'DOI':doi,'title':[title],'type':'journal-article',
              'container-title':['Nature Communications'],'publisher':'Springer Nature',
              'published-online':{'date-parts':[[2025,2,10]]},'is-referenced-by-count':4}
        with tempfile.TemporaryDirectory() as tmp,patch('update.ROOT',Path(tmp)),patch('summarize.ROOT',Path(tmp)):
            path=Path(tmp)/'data/verified_paper_sources.json';path.parent.mkdir()
            path.write_text(json.dumps({doi:entry}))
            with patch('update.fetch',side_effect=lambda _:json.dumps({'message':work})) as fetcher:
                rows=verified_fulltext_candidates(TODAY,set())
                self.assertEqual(rows[0]['citations'],4)
                self.assertEqual(rows[0]['published'],'2025-02-10')
                self.assertTrue(human_research_source(rows[0]['abstract']))
                self.assertFalse(relevant(rows[0],1))
                self.assertFalse(relevant(rows[0],2))
                work['is-referenced-by-count']=5
                row=verified_fulltext_candidates(TODAY,set())[0]
                self.assertTrue(relevant(row,2))
                self.assertEqual(row['abstract_source'],entry['source'])
                # An incomplete search result cannot erase the reviewed methods.
                merged=merge_paper_sources([dict(row,abstract='No methods in this abstract.',abstract_source=''),row])
                self.assertEqual(merged[0]['abstract'],notes)
                fetcher.reset_mock()
                self.assertEqual(verified_fulltext_candidates(TODAY,{'doi:'+doi}),[])
                fetcher.assert_not_called()
                title_keys=item_keys(row,'papers')-{'doi:'+doi}
                self.assertEqual(verified_fulltext_candidates(TODAY,title_keys),[])
                path.write_text(json.dumps({doi:{**entry,'discover':False}}))
                fetcher.reset_mock()
                self.assertEqual(verified_fulltext_candidates(TODAY,set()),[])
                fetcher.assert_not_called()

    def test_verified_fulltext_discovery_rejects_mismatches_and_retractions(self):
        doi='10.1234/study';title='Human memory studied with neural networks'
        entry={'doi':doi,'title':title,'source':'https://publisher.example/article',
               'checked_on':'2026-10-12','notes':'Researchers model human memory and compare predictions with patients. '*6,'discover':True}
        work={'DOI':doi,'title':[title],'type':'journal-article','container-title':['Nature'],
              'published-online':{'date-parts':[[2025,2,10]]},'is-referenced-by-count':20}
        with tempfile.TemporaryDirectory() as tmp,patch('update.ROOT',Path(tmp)),patch('summarize.ROOT',Path(tmp)):
            path=Path(tmp)/'data/verified_paper_sources.json';path.parent.mkdir()
            path.write_text(json.dumps({doi:entry}))
            for change in ({'DOI':'10.1234/other'},{'title':['A different study']}):
                with patch('update.fetch',return_value=json.dumps({'message':{**work,**change}})):
                    with self.assertRaises(ValueError):verified_fulltext_candidates(TODAY,set())
            for change in ({'type':'posted-content'},{'update-to':[{'type':'retraction'}]},
                           {'published-online':{'date-parts':[[2027,1,1]]}}):
                with patch('update.fetch',return_value=json.dumps({'message':{**work,**change}})):
                    self.assertEqual(verified_fulltext_candidates(TODAY,set()),[])

    def test_verified_discovery_recovers_partial_date_only_with_verified_day(self):
        doi='10.1234/partial';title='Human memory studied with language models'
        entry={'doi':doi,'title':title,'source':'https://publisher.example/article',
               'checked_on':'2026-09-16','notes':'Researchers compare language model predictions with observed human memory responses. '*6,'discover':True}
        work={'DOI':doi,'title':[title],'type':'journal-article','container-title':['Journal'],
              'published-print':{'date-parts':[[2026,11]]},'is-referenced-by-count':3}
        with tempfile.TemporaryDirectory() as tmp,patch('update.ROOT',Path(tmp)),patch('summarize.ROOT',Path(tmp)):
            path=Path(tmp)/'data/verified_paper_sources.json';path.parent.mkdir()
            path.write_text(json.dumps({doi:entry}))
            dates=path.with_name('publication_dates.json')
            with patch('update.fetch',return_value=json.dumps({'message':work})):
                self.assertEqual(verified_fulltext_candidates(TODAY,set()),[])
                dates.write_text(json.dumps({doi:{'published':'2026-05-08','source':entry['source']}}))
                row=verified_fulltext_candidates(TODAY,set())[0]
                self.assertEqual(row['published'],'2026-05-08')
                self.assertEqual(row['publication_date_source'],entry['source'])
                self.assertEqual(row['citations'],3)
                self.assertEqual(verified_fulltext_candidates(TODAY,{'doi:'+doi}),[])
                for change in ({'published':'2027-01-01'},{'published':'2026-05'}, {'source':'unverified'}):
                    dates.write_text(json.dumps({doi:{'published':'2026-05-08','source':entry['source'],**change}}))
                    with self.assertRaises(ValueError):verified_fulltext_candidates(TODAY,set())
                dates.write_text(json.dumps({doi:{'published':'2026-05-08','source':entry['source']}}))
            for change in ({'type':'posted-content'},{'update-to':[{'type':'retraction'}]}):
                with patch('update.fetch',return_value=json.dumps({'message':{**work,**change}})):
                    self.assertEqual(verified_fulltext_candidates(TODAY,set()),[])

    def test_human_hippocampus_models_keep_ai_citation_and_human_gates(self):
        p=paper('10.1038/s41586-026-10448-0',
            'Plasticity and language in the anaesthetized human hippocampus',
            abstract='We recorded neural activity in patients and used a recurrent neural network to model cognitive processing.',
            citations=11)
        self.assertTrue(relevant(p,2))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(p,1))  # A recurrent network is not an LLM.
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,abstract='We recorded neural activity in patients.'),2))
        self.assertFalse(relevant(dict(p,title='Plasticity in the mouse hippocampus'),2))
        self.assertFalse(human_research_source('We trained a neural network to simulate cognitive processing.'))
        semantics=paper('10.1038/s41593-026-02436-4',
            'A population code for semantics in human hippocampus',
            abstract='We model neural activity from patients listening to speech using large language model embeddings.',
            citations=0)
        self.assertTrue(relevant(semantics,1))
        self.assertTrue(human_research_source(semantics['abstract']))
        self.assertFalse(relevant(semantics,2))

    def test_verified_online_dates_apply_before_age_filtering(self):
        today=dt.date(2026,10,8)
        old=paper('10.1056/nejmoa2511774','Obesity treatment',published='2025-11-06',citations=9999)
        eligible=paper('10.1/hot','Quantum materials',citations=100)
        pool=apply_publication_date_corrections([old,eligible,paper('10.1/a'),paper('10.1/b')],today)
        self.assertEqual(pool[0]['published'],'2025-09-16')
        self.assertTrue(pool[0]['publication_date_source'].startswith('https://'))
        self.assertEqual(pool[1]['published'],eligible['published'])
        self.assertNotEqual(select_papers(pool,set(),today)[2]['doi'],old['doi'])
        with self.assertRaises(ValueError):
            apply_publication_date_corrections([paper('10.1056/nejmoa2508800')],dt.date(2025,1,1))

    def test_human_object_concepts_and_visual_representations_keep_evidence_gates(self):
        concepts=paper('10.1038/s42256-025-01049-z',
            'Human-like object concept representations emerge naturally in multimodal large language models',
            abstract='We compared model embeddings with human judgments and neural activity patterns.')
        self.assertTrue(relevant(concepts,1))
        self.assertTrue(human_research_source(concepts['abstract']))
        vision=paper('10.1038/s41586-025-09631-6',
            'Aligning machine and human visual representations across abstraction levels',
            abstract='Deep neural networks were aligned to human judgements in similarity tasks.',citations=20)
        self.assertTrue(relevant(vision,2))
        self.assertFalse(relevant(vision,1))
        self.assertFalse(relevant(dict(vision,citations=4),2))
        self.assertFalse(relevant(dict(vision,abstract='We analyzed human judgements using questionnaires.'),2))
        self.assertFalse(human_research_source('We propose future research on human-like object concepts in language models.'))

    def test_verified_exclusions_are_scoped_to_slots_and_preserve_other_papers(self):
        rows=apply_editorial_exclusions([
            paper('https://doi.org/10.46627/SIPOSE.V5I3.676'),
            paper('10.1021/acselectrochem.5c00334'),paper('10.1/genuine')])
        self.assertFalse(relevant(rows[0],1))
        self.assertFalse(relevant(rows[0],2))
        self.assertTrue(relevant(rows[0],3))
        self.assertFalse(any(relevant(rows[1],slot) for slot in (1,2,3)))
        self.assertTrue(relevant(rows[2],1))

    def test_generation_reaches_human_study_after_twelve_ineligible_candidates(self):
        rejected=[paper(f'10.1/discussion-{i}',citations=0) for i in range(13)]
        eligible=paper('10.1/human-study',published='2025-07-03',citations=0)
        human_ai=paper('10.1/brain-study','AI models predict human decision-making',
                       abstract='Artificial intelligence predicts human choices from participants.',citations=5)
        hot=paper('10.1/hot','Quantum materials',citations=300)
        pool=[*rejected,eligible,human_ai,hot]
        examined=[]
        def source(item,kind,fetch):
            examined.append(item['doi'])
            text=('We discuss language models without conducting experiments.'
                  if item['doi'].startswith('10.1/discussion-') else
                  'We evaluated model predictions against observed choices from human participants.')
            return text,item['url']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'data').mkdir()
            (root/'data'/'sources.json').write_text(json.dumps({'feeds':[{'company':'Test','url':'https://example.com/feed'}],'pages':[]}))
            with patch('update.ROOT',root),patch('update.DATA',root/'data'/'issues'), \
                 patch('update.crossref',return_value=pool),patch('update.europe_pmc_candidates',return_value=[]), \
                 patch('update.fetch',return_value='<rss/>'),patch('update.parse_feed',return_value=[]), \
                 patch('update.source_text',side_effect=source),patch('update.enrich',lambda issue,fetch:issue), \
                 redirect_stdout(io.StringIO()):
                issue=generate(TODAY)
        self.assertEqual([p['doi'] for p in issue['papers']],['10.1/human-study','10.1/brain-study','10.1/hot'])
        self.assertTrue(all(p['doi'] in examined for p in rejected))

    def test_brain_tumor_classification_does_not_fill_human_research_slots(self):
        p=paper('10.1186/s12880-024-01476-1',
                'Efficient brain tumor grade classification using ensemble deep learning models',
                abstract='The human brain controls cognition. We classify tumors in magnetic resonance images using deep learning.',
                citations=31)
        for title in (p['title'], 'Large language models for brain tumour classification',
                      'Deep learning for glioma segmentation'):
            for slot in (1,2):
                self.assertFalse(relevant(dict(p,title=title),slot))
        self.assertTrue(relevant(p,3))
        brain=paper('10.1007/s11571-025-10252-y',
                    'Teaching CORnet human fMRI representations for enhanced model-brain alignment',
                    abstract='Deep learning models were aligned to human brain responses using fMRI and compared with EEG.',citations=5)
        self.assertTrue(relevant(brain,2))
        selected=select_papers([paper('10.1/llm'),p,brain,paper('10.1/hot','Quantum materials',citations=300)],set(),TODAY)
        self.assertEqual(selected[1]['doi'],brain['doi'])

    def test_human_ai_slot_requires_ai_and_a_human_research_subject(self):
        self.assertFalse(relevant(paper('10.1/old','Bioaccumulation of microplastics in decedent human brains',abstract='We measured plastic in tissue.'),2))
        self.assertFalse(relevant(paper('10.1/dna','Foundation models for human genomics',abstract='A transformer trained on DNA.'),2))
        self.assertTrue(relevant(paper('10.1/new','Using deep learning to predict human decision-making',abstract='We tested human choice predictions.'),2))
        self.assertFalse(relevant(paper('10.1/theory','Artificial Intelligence and the Psychology of Human Connection',abstract='This article introduces a middle-range theoretical framework and proposes a research agenda.'),2))
        self.assertFalse(relevant(paper('10.1/forum','How AI is rewiring the human brain',abstract='This Open Forum paper develops a discussion framework for cognitive sovereignty.'),2))
        self.assertFalse(relevant(paper('10.1/model','Explainable Artificial Intelligence (XAI) towards Model Personality in NLP task',abstract='We study model personality with LIME and SHAP in sentiment analysis.'),2))
        self.assertFalse(relevant(paper('10.1/model','Personality in large language models',abstract='We assess personality traits of artificial agents.'),1))
        self.assertTrue(relevant(paper('10.1/person','Large language models predict human personality',abstract='We predict personality scores from human participants.'),2))
        self.assertFalse(relevant(paper('10.1/clinical','Benchmark evaluation of DeepSeek large language models in clinical decision-making',abstract='We tested clinical accuracy on medical questions.'),1))
        self.assertFalse(relevant(paper('10.1/ai-only','Visual cognition in multimodal large language models',abstract='We assess AI performance in intuitive physics and visual benchmarks.'),2))
        self.assertFalse(relevant(paper('10.1/ai-only','Visual cognition in multimodal large language models',abstract='We compare visual cognition in LLMs with human performance.'),1))

    def test_human_memory_predictions_qualify_without_model_memory_false_positive(self):
        p=paper('10.1038/s41598-025-22290-x',
                'Judgments of learning distinguish humans from large language models in predicting memory',
                abstract='Large language models mimic human cognition. We compare their predictions with human memory performance.',
                journal='Scientific Reports',citations=7)
        self.assertTrue(relevant(p,1))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(is_nsc(p))
        fleeting=paper('10.1162/tacl.a.688',
                       'Human-like Fleeting Memory Improves Language Learning but Impairs Reading Time Prediction in Transformer Language Models',
                       abstract='Cognitive scientists compared human reading behavior with language-model predictions.',citations=0)
        self.assertTrue(relevant(fleeting,1))
        self.assertFalse(relevant(fleeting,2))  # Citation requirement is unchanged.
        for title in ('The mosaic memory of large language models',
                      'Analog in-memory computing for large language models'):
            self.assertFalse(relevant(dict(p,title=title),1))
        prior=paper('10.1/seen')
        selected=select_papers([prior,p,paper('10.1/ai'),paper('10.1/hot','Quantum materials',citations=500)],
                               item_keys(prior,'papers'),TODAY)
        self.assertEqual(selected[0]['doi'],'10.1/ai')  # NSC preference is unchanged.
        self.assertNotEqual(selected[0]['doi'],prior['doi'])

    def test_biological_neural_networks_are_not_an_ai_method(self):
        p=paper('10.1523/jneurosci.2404-24.2025',
                'Time-Resolved Aperiodic and Oscillatory Dynamics during Human Visual Memory Encoding',
                abstract='Biological neural networks translate sensory information into neural code. We analyzed human EEG recordings.',
                citations=26)
        self.assertFalse(relevant(p,2))
        self.assertTrue(human_research_source(p['abstract']))
        p['abstract']+=' We trained an artificial neural network to predict memory from human brain activity.'
        self.assertTrue(relevant(p,2))

    def test_sentence_representations_require_humans_and_keep_citation_threshold(self):
        p=paper('10.1038/s41562-025-02297-0',
                'Active use of latent tree-structured sentence representation in humans and large language models',
                abstract='',citations=4)
        self.assertTrue(relevant(p,1))
        self.assertFalse(relevant(p,2))
        self.assertTrue(relevant(dict(p,citations=5),2))
        self.assertFalse(human_research_source('Language models delete word sequences according to syntactic rules.'))
        self.assertTrue(human_research_source('Participants and language models completed a word deletion task.'))
        for title in ('Sentence representation in large language models',
                      'Human sentence representation without computational models'):
            self.assertFalse(relevant(dict(p,title=title),1))

    def test_neural_concept_formation_is_ai_research_not_automatically_llm_research(self):
        p=paper('10.1038/s43588-026-00956-4',
                'A neural network for modeling human concept formation, understanding and communication',
                abstract='A neural network learns conceptual representations. Model-brain comparisons use human fMRI data.',citations=5)
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(p,1))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertTrue(human_research_source(p['abstract']))

    def test_pnas_human_reasoning_is_not_mistaken_for_conference_proceedings(self):
        raw={'type':'journal-article','DOI':'10.1073/pnas.2520077122',
             'title':['The cost of thinking is similar between large reasoning models and humans'],
             'container-title':['Proceedings of the National Academy of Sciences'],
             'published-online':{'date-parts':[[2025,11,19]]},'is-referenced-by-count':10,
             'abstract':'Neural network models capture human cognition. Across seven tasks, models predict human reaction times.'}
        p=normalize_work(raw,TODAY)
        self.assertIsNotNone(p)
        self.assertTrue(relevant(p,2))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertIsNone(normalize_work(dict(raw,DOI='10.1/conference',**{'container-title':['Proceedings of a Human Cognition Conference']}),TODAY))
        self.assertIsNone(normalize_work(dict(raw,title=['Human cognition: A Review']),TODAY))
        self.assertIsNone(normalize_work(dict(raw,DOI='10.1/not-pnas'),TODAY))

    def test_hot_paper_requires_established_publication_source(self):
        self.assertFalse(relevant(paper('10.1/spam','Writing better scientific articles',publisher='Unknown journal network',citations=10000),3))
        self.assertTrue(relevant(paper('10.1/physics','Quantum materials',publisher='American Physical Society (APS)'),3))

    def test_simulated_participants_are_not_human_research_data(self):
        title='Large language models display human-like social desirability biases in Big Five personality surveys'
        abstract=('LLMs can simulate human participants. We gave personality questions to several models '
                  'and measured their response bias. This limits their use as proxies for human participants.')
        for slot in (1,2):
            self.assertFalse(relevant(paper('10.1/model-bias',title,abstract=abstract),slot))
        self.assertFalse(human_research_source(abstract))
        self.assertFalse(human_research_source('LLMs simulate data from human respondents and act as substitutes for human subjects.'))
        self.assertTrue(human_research_source(abstract+' We also compared predictions with ratings from 200 human participants.'))
        self.assertTrue(human_research_source('Artificial intelligence helped align histological sections of human brains with magnetic resonance images.'))

    def test_abstract_identified_reviews_do_not_fill_any_slot(self):
        for abstract in ('This review emphasizes the responsible integration of AI.',
                         'Our comprehensive review summarizes human brain research.'):
            for slot in (1,2,3):
                self.assertFalse(relevant(paper('10.1/review',abstract=abstract),slot))
        self.assertTrue(relevant(paper('10.1/data',abstract='Participants reviewed their diaries before making human choices.'),2))

    def test_bot_societies_require_an_observed_human_comparison(self):
        abstract=('AI chatbots mimic human behaviour in psychological tasks. '
                  'In a large simulated online society of AI chatbots, communities formed '
                  'among 33,299 bots. Artificial societies of AI chatbots may simulate human collectives.')
        self.assertFalse(human_research_source(abstract))
        self.assertFalse(human_research_source(abstract+' We simulated human participants.'))
        self.assertTrue(human_research_source(abstract+' We compared results with observations from real humans.'))
        self.assertTrue(human_research_source(abstract+' We compared responses from 200 human participants.'))

    def test_llm_report_generation_does_not_count_as_modelling_people(self):
        p=paper('10.1/report','Encoded EEG-based brain-computer interfaces with clinical LLM applications',
                abstract='Neural networks classify human brain activity using EEG from human subjects. We integrated an LLM (GPT-4) '
                         'to generate clinical-style summaries based on model outputs.')
        self.assertFalse(relevant(p,1))
        self.assertTrue(relevant(p,2))
        self.assertFalse(relevant(dict(p,abstract='Human EEG data.',_excluded_slots=[1]),1))
        self.assertTrue(relevant(dict(p,_excluded_slots=[1]),2))
        selected=select_papers([paper('10.1/model'),dict(p,_excluded_slots=[1]),
                                paper('10.1/hot','Quantum materials')],set(),TODAY)
        self.assertEqual(selected[1]['doi'],p['doi'])
        self.assertNotIn('_excluded_slots',selected[1])

    def test_human_social_experiments_and_empathy_still_require_evidence(self):
        p=paper('10.1/social','Large language models can predict the results of social science experiments',
                abstract='We predict treatment effects in 70 experiments involving 119,330 participants.')
        self.assertTrue(relevant(p,1))
        self.assertTrue(human_research_source(p['abstract']))
        p=paper('10.1/empathy','People choose to receive human empathy despite rating AI empathy higher',
                abstract='Four studies measured participant choices and responses to AI emotional support.',citations=14)
        self.assertTrue(relevant(p,2))
        self.assertTrue(human_research_source(p['abstract']))
        self.assertFalse(relevant(dict(p,citations=4),2))
        self.assertFalse(relevant(dict(p,publication_types=['Review']),2))
    def test_reports_and_conceptual_items_do_not_fill_slots(self):
        for title in ('Qwen Technical Report','The Concise Guide to PHARMACOLOGY 2025/26: Introduction and Other Protein Targets','Human cognition: a systematic review','Human behaviour: a conceptual analysis','Retraction: Human cognition'):
            self.assertFalse(relevant(paper('10.1/no',title),1))
            self.assertFalse(relevant(paper('10.1/no',title),2))
            self.assertFalse(relevant(paper('10.1/no',title),3))

    def test_nsc_requires_actual_journal_brand(self):
        self.assertTrue(is_nsc(paper('10.1/a')))
        self.assertFalse(is_nsc(paper('10.1/a',journal='Scientific Reports')))
        self.assertFalse(is_nsc(paper('10.1/a',journal='Science of The Total Environment',publisher='Elsevier')))

    def test_human_genomics_is_not_llm_modelling_of_people(self):
        self.assertFalse(relevant(paper('10.1/dna','Nucleotide Transformer: building and evaluating robust foundation models for human genomics'),1))
        self.assertTrue(relevant(paper('10.1/mind','A foundation model to predict and capture human cognition'),1))

    def test_foundation_model_requires_language_evidence_for_llm_slot(self):
        brain=paper('10.1038/s41593-026-02202-6',
                    'A generalizable foundation model for analysis of human brain MRI',
                    abstract='Artificial intelligence applied to brain MRI: a foundation model learns representations from 48,965 brain MRIs using self-supervised visual encoders.')
        self.assertFalse(relevant(brain,1))
        cognitive=paper('10.1/centaur','A foundation model to predict and capture human cognition',
                        abstract='We fine-tuned a large language model on human behavioural data to predict participant choices.')
        self.assertTrue(relevant(cognitive,1))
        selected=select_papers([brain,cognitive,paper('10.1/second'),paper('10.1/hot','Quantum materials',citations=300)],set(),TODAY)
        self.assertNotEqual(selected[0]['doi'],brain['doi'])

    def test_unique_doi_and_unseen_preference(self):
        pool=[paper('10.1/seen',citations=1000),paper('10.1/a'),paper('10.1/b'),paper('10.1/c','Quantum materials',journal='Physics',publisher='APS',citations=300)]
        result=select_papers(pool,item_keys(pool[0],'papers'),TODAY)
        self.assertEqual(len({x['doi'] for x in result}),3)
        self.assertEqual([x['slot'] for x in result],[1,2,3])
        self.assertNotEqual(result[0]['doi'],'10.1/seen')

    def test_seen_papers_never_reappear_when_pool_is_exhausted(self):
        pool=[paper('10.1/a'),paper('10.1/b'),paper('10.1/c','Quantum materials')]
        seen=set().union(*(item_keys(p,'papers') for p in pool))
        with self.assertRaises(RuntimeError):select_papers(pool,seen,TODAY)

    def test_doi_variants_and_title_aliases_are_always_excluded(self):
        prior=paper('https://doi.org/10.1/OLD','Human cognition model',title_zh='人类认知模型')
        variants=[paper('10.1/old','Different title'),paper('10.1/changed','HUMAN COGNITION MODEL!'),paper('10.1/translated','人类认知模型')]
        seen=item_keys(prior,'papers')
        self.assertTrue(all(item_keys(p,'papers') & seen for p in variants))

    def test_no_qualifying_papers_fails(self):
        with self.assertRaises(RuntimeError):select_papers([],set(),TODAY)

    def test_future_metadata_and_partial_dates_are_rejected(self):
        raw={'type':'journal-article','DOI':'10.1/x','title':['Human cognition'],'container-title':['Nature'],'published':{'date-parts':[[2027,1,1]]}}
        self.assertIsNone(normalize_work(raw,TODAY))
        raw['published']={'date-parts':[[2026,9]]}
        self.assertIsNone(normalize_work(raw,TODAY))

    def test_explicit_online_date_takes_precedence_over_issue_date(self):
        raw={'type':'journal-article','DOI':'10.1088/1475-7516/2025/11/063',
             'title':['Constraints on cosmological models'],'container-title':['Journal of Cosmology and Astroparticle Physics'],
             'published-print':{'date-parts':[[2025,11,1]]},'published-online':{'date-parts':[[2025,11,19]]}}
        self.assertEqual(normalize_work(raw,TODAY)['published'],'2025-11-19')
        raw['published-online']={'date-parts':[[2025,10,29]]}
        self.assertEqual(normalize_work(raw,TODAY)['published'],'2025-10-29')
        raw['published-online']={'date-parts':[[2025,11]]}
        self.assertEqual(normalize_work(raw,TODAY)['published'],'2025-11-01')
        raw['published-online']={'date-parts':[[2027,1,1]]}
        self.assertIsNone(normalize_work(raw,TODAY))

    def test_nonresearch_titles_and_subtitles_are_rejected(self):
        raw={'type':'journal-article','DOI':'10.1/x','title':['Ovarian Cancer'],
             'container-title':['JAMA'],'published':{'date-parts':[[2026,7,1]]}}
        for title,subtitle in [('Ovarian Cancer','A Review'),
                               ('Nomenclature for Factors of the HLA System, 2026',''),
                               ('Guidelines for accurate evaluation of photodetectors based on emerging semiconductor technologies',''),
                               ('Muscle health: 2025 Consensus Update','')]:
            with self.subTest(title=title):
                self.assertIsNone(normalize_work(dict(raw,title=[title],subtitle=[subtitle]),TODAY))
        original=dict(raw,title=['Predicting human decisions'],subtitle=['An experimental study'])
        self.assertEqual(normalize_work(original,TODAY)['title'],'Predicting human decisions')

class NetworkTests(unittest.TestCase):
    def test_nature_direct_abstract_fallback_requires_matching_doi(self):
        abstract='We compared language model representations with human judgments and neural activity patterns. '*5
        for doi in ('10.1038/s42256-025-01049-z','10.1057/s41599-026-08299-1'):
            with self.subTest(doi=doi):
                item=paper(doi,abstract='')
                direct='https://www.nature.com/articles/'+doi.split('/',1)[1]
                def source(url,doi=doi):
                    if url==direct:
                        return '<meta name="citation_doi" content="'+doi+'"><meta name="citation_abstract" content="'+abstract+'">'
                    raise OSError('Unavailable redirect or index')
                text,url=source_text(item,'papers',source)
                self.assertEqual(url,direct)
                self.assertIn('human judgments',text)
                with self.assertRaises(ValueError):
                    source_text(item,'papers',lambda url:source(url,doi='10.1038/wrong'))

    def test_human_concepts_require_observed_norm_samples(self):
        abstract=('We compare representations of 4,442 lexical concepts between humans '
                  '(the Glasgow Norms 1, N = 829; and the Lancaster Norms 2, N = 3,500) '
                  'and large language models with and without visual learning.')
        p=paper('10.1038/s41562-025-02203-8',
                'Large language models without grounding recover non-sensorimotor but not sensorimotor features of human concepts',
                abstract=abstract)
        self.assertTrue(relevant(p,1))
        self.assertTrue(human_research_source(abstract))
        self.assertFalse(human_research_source('We discuss human concepts and suggest using the Glasgow Norms in future work.'))
        self.assertFalse(human_research_source('We compare concepts between humans (the Glasgow Norms) and models.'))
        self.assertFalse(human_research_source('We compare concepts between models (the Glasgow Norms, N = 829) and other models.'))
        self.assertFalse(human_research_source('We create an artificial society of AI agents. '+abstract))
        self.assertFalse(human_research_source('We use language models as test subjects. '+abstract))

    def test_observed_user_debates_qualify_but_bot_societies_do_not(self):
        self.assertTrue(human_research_source('We map online user debate data into a language-model embedding space to predict individual beliefs.'))
        self.assertFalse(human_research_source('We create a simulated society of AI agents and collect online user debate data from those agents.'))
        self.assertFalse(human_research_source('We propose future studies of online debate and belief formation.'))

    def test_gzip_feed_is_decoded_before_xml_parsing(self):
        rss='<rss><channel><item><title>新模型发布</title><link>https://example.com/model</link><pubDate>2026-09-15</pubDate></item></channel></rss>'
        for body in (rss.encode(),gzip.compress(rss.encode())):
            with self.subTest(compressed=body.startswith(b'\x1f\x8b')),patch('update.urllib.request.urlopen',return_value=io.BytesIO(body)):
                rows=parse_feed(fetch('https://example.com/rss'),{'company':'Google DeepMind','url':'https://example.com/rss'},TODAY)
            self.assertEqual([r['title'] for r in rows],['新模型发布'])

    def test_human_diaries_and_reward_datasets_are_research_evidence(self):
        self.assertTrue(human_research_source('Across two samples, daily video diaries and self-report measures were compared.'))
        self.assertTrue(human_research_source('We applied neural networks to a large dataset of human reward-learning behaviour.'))
        self.assertFalse(human_research_source('We use large language models (LLMs) as test subjects. Two samples completed self-report measures.'))
        self.assertFalse(human_research_source('We propose ecological momentary assessment as a future application.'))

    def test_cleaning_preserves_comparisons_and_following_safety_results(self):
        raw='<p>Survival improved (P<0.001). Grade 3 events: 30%.</p><h4>Conclusion</h4><p>Benefit was observed.</p>'
        for clean in (clean_metadata,clean_summary):
            text=clean(raw)
            self.assertIn('P<0.001',text)
            self.assertIn('Grade 3 events: 30%',text)
            self.assertIn('Benefit was observed.',text)
            self.assertNotIn('<p>',text)
            self.assertEqual(clean(text),text)

    def test_indexed_discovery_verifies_doi_and_preserves_abstract(self):
        abstract='We analyzed human choices from participants using language models to predict individual decisions. '*5
        row={'doi':'10.1234/indexed','title':'Language models predict human cognition','abstractText':abstract,'pubTypeList':{'pubType':['Journal Article']}}
        work={'DOI':row['doi'],'type':'journal-article','title':[row['title']], 'container-title':['Nature Human Behaviour'],'publisher':'Springer Nature','published':{'date-parts':[[2026,7,1]]},'is-referenced-by-count':8}
        def source(url):
            return json.dumps({'message':work} if 'api.crossref.org' in url else {'resultList':{'result':[row]}})
        with patch('update.fetch',side_effect=source):
            rows=europe_pmc_candidates('human cognition',TODAY,set())
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['citations'],8)
        self.assertEqual(rows[0]['abstract'],abstract.strip())
        self.assertIn('europepmc',rows[0]['abstract_source'])
        def intermittent(url):
            if 'sort_date%3Ay' in url:raise OSError('Temporary search disconnect')
            return source(url)
        with patch('update.fetch',side_effect=intermittent):
            self.assertEqual(len(europe_pmc_candidates('human cognition',TODAY,set())),1)
        work['DOI']='10.1234/wrong'
        with patch('update.fetch',side_effect=source):
            self.assertEqual(europe_pmc_candidates('human cognition',TODAY,set()),[])

    def test_indexed_discovery_skips_reviews_and_seen_records(self):
        abstract='We analyzed human choices from participants using language models to predict individual decisions. '*5
        rows=[{'doi':'10.1234/review','title':'Language models predict human cognition','abstractText':abstract,'pubTypeList':{'pubType':['Review','Journal Article']}},
              {'doi':'10.1234/seen','title':'Language models predict human cognition','abstractText':abstract,'pubTypeList':{'pubType':['Journal Article']}}]
        with patch('update.fetch',return_value=json.dumps({'resultList':{'result':rows}})) as source:
            self.assertEqual(europe_pmc_candidates('cognition',TODAY,{'doi:10.1234/seen'}),[])
        self.assertTrue(all('europepmc' in c.args[0] for c in source.call_args_list))

    def test_source_merge_keeps_indexed_evidence_in_either_completion_order(self):
        indexed=paper('10.1/a',abstract='Human participants completed the experiment.',abstract_source='https://europepmc.org/article/MED/123',publication_types=['Journal Article'])
        empty=paper('10.1/a',abstract='')
        for rows in ([indexed,empty],[empty,indexed]):
            merged=merge_paper_sources(rows)
            self.assertEqual(len(merged),1)
            self.assertEqual(merged[0]['abstract'],indexed['abstract'])
            self.assertEqual(merged[0]['abstract_source'],indexed['abstract_source'])
        self.assertFalse(relevant(paper('10.1/p',publication_types=['Perspective']),1))
        self.assertFalse(HUMAN_DATA.search('We chart metaphors of machine cognition and propose a philosophical framework.'))
        self.assertTrue(HUMAN_DATA.search('We analyze neural datasets to predict brain responses.'))
        self.assertFalse(human_research_source('We use large language models (LLMs) as test subjects. Results mirror earlier studies with human participants.'))

    def test_rate_limit_uses_bounded_retry_after(self):
        for retry,delay in [('17',17),('9999',60),('',10)]:
            error=urllib.error.HTTPError('https://api.crossref.org/works',429,'Rate limit',{'Retry-After':retry},None)
            with self.subTest(retry=retry),patch('update.urllib.request.urlopen',side_effect=[error,io.BytesIO(b'ok')]),patch('update.time.sleep') as sleep:
                self.assertEqual(fetch('https://api.crossref.org/works'),'ok')
                sleep.assert_called_once_with(delay)

    def test_persistent_rate_limit_stops_after_bounded_retries(self):
        error=urllib.error.HTTPError('https://api.crossref.org/works',429,'Rate limit',{},None)
        with patch('update.urllib.request.urlopen',side_effect=error) as request,patch('update.time.sleep') as sleep:
            with self.assertRaises(urllib.error.HTTPError):fetch('https://api.crossref.org/works')
            self.assertEqual(request.call_count,4)
            self.assertEqual([c.args[0] for c in sleep.call_args_list],[10,20,40])

class ParsingTests(unittest.TestCase):
    def test_rss_excludes_only_the_configured_article(self):
        rss = '''<rss><channel>
            <item><title>Omitted report</title><link>https://example.com/report/?utm_source=rss</link><pubDate>2026-09-15</pubDate></item>
            <item><title>New model</title><link>https://example.com/next/</link><pubDate>2026-09-15</pubDate></item>
        </channel></rss>'''
        config = {'company': 'Example', 'url': 'https://example.com/rss',
                  'exclude_urls': ['https://www.example.com/report']}
        self.assertEqual([item['title'] for item in parse_feed(rss, config, TODAY)], ['New model'])

    def test_nvidia_game_catalogue_does_not_displace_ai_news(self):
        articles=[('Fall Into 25 New Games on GeForce NOW This October','geforce-now-thursday-october-2026-games-list'),
                  ('Cloud Deployment Incoming: Call of Duty Arrives on GeForce NOW','geforce-now-thursday-call-of-duty'),
                  ('How NVIDIA GPUs Help Accelerate OpenAI Models','gpus-openai-models'),
                  ('New AI Rendering Model for Games','neural-rendering-model')]
        rss='<rss><channel>'+''.join(f'<item><title>{title}</title><link>https://blogs.nvidia.com/blog/{slug}/</link><pubDate>2026-09-15</pubDate></item>' for title,slug in articles)+'</channel></rss>'
        rows=parse_feed(rss,{'company':'NVIDIA','url':'https://blogs.nvidia.com/feed/'},TODAY)
        self.assertEqual([r['title'] for r in rows],[a[0] for a in articles[2:]])

    def test_rss_filters_future_and_stale_items(self):
        rss='<rss><channel>'+''.join(f'<item><title>Release {i}</title><link>https://example.com/{i}</link><pubDate>{d}</pubDate></item>' for i,d in enumerate(['2026-09-15','2026-09-17','2025-09-15']))+'</channel></rss>'
        result=parse_feed(rss,{'company':'OpenAI','url':'https://example.com/rss'},TODAY)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['published'],'2026-09-15')

    def test_atom_stable_releases_only(self):
        atom='<feed xmlns="http://www.w3.org/2005/Atom">'+''.join(f'<entry><title>{v}</title><link href="https://github.com/QwenLM/qwen-code/releases/{i}"/><updated>2026-09-15T08:00:00Z</updated></entry>' for i,v in enumerate(['Release v1.2.3','Release v1.2.3-nightly','cua-driver-rs v1.2.3']))+'</feed>'
        r=parse_feed(atom,{'company':'Qwen','url':'https://example.com/feed'},TODAY)
        self.assertEqual(len(r),1)
        self.assertTrue(r[0]['title'].startswith('Qwen Code'))

    def test_html_dates_and_source_domain(self):
        content='<a href="/news/a"><time datetime="2026-09-10">Sep 10, 2026</time><h3>New model release</h3></a><a href="https://evil.example/news/b">Sep 10, 2026 Fake</a>'
        rows=parse_page(content,{'company':'Anthropic','url':'https://www.anthropic.com/news','path_prefixes':['/news/']},TODAY)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['title'],'New model release')

    def test_news_company_diversity_and_domestic_source(self):
        rows=[{'url':f'https://example.com/{c}/{i}','title':f'{c} release {i}','company':c,'published':'2026-09-15'} for c in ['OpenAI','DeepSeek','Anthropic','Google DeepMind','NVIDIA'] for i in range(3)]
        result=choose_news(rows,set())
        self.assertEqual(len(result),6)
        self.assertEqual(len({r['company'] for r in result}),5)

    def test_old_news_and_tracking_variants_are_not_reused(self):
        old={'url':'https://www.example.com/news/model/','title':'New model release','company':'DeepSeek','published':'2026-09-10'}
        same_url={**old,'url':'https://example.com/news/model?utm_source=rss#section','title':'模型发布'}
        same_title={**old,'url':'https://example.com/new-path','title':'NEW MODEL RELEASE!'}
        fresh={**old,'url':'https://example.com/news/new','title':'A separate new model'}
        self.assertEqual(choose_news([same_url,same_title],item_keys(old,'news')),[])
        self.assertEqual(choose_news([same_url,same_title,fresh],item_keys(old,'news')),[fresh])
        self.assertNotEqual(canonical_url('https://qwen.ai/blog?id=one'),canonical_url('https://qwen.ai/blog?id=two'))

    def test_same_issue_news_deduplicates_titles_and_urls(self):
        a={'url':'https://example.com/a','title':'New AI model','company':'OpenAI','published':'2026-09-15'}
        self.assertEqual(len(choose_news([a,{**a,'url':'https://example.com/b','title':'NEW AI MODEL!'}],set())),1)

class PublicationTests(unittest.TestCase):
    def test_history_is_cumulative_and_dry_read_is_non_mutating(self):
        seed=json.loads((build.DATA/'2026-09-15.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            data=Path(temp)/'issues';data.mkdir()
            issue_path=data/f"{seed['date']}.json"
            issue_path.write_text(json.dumps(seed))
            history=load_history(data)
            save_history(data,history)
            self.assertEqual(len(history['papers']),3)
            self.assertEqual(len(history['news']),5)
            before=(data.parent/'history.json').read_bytes()
            self.assertEqual(history,load_history(data))
            self.assertEqual(before,(data.parent/'history.json').read_bytes())
            next_issue=copy.deepcopy(seed)
            next_issue['date']=str(dt.date.fromisoformat(seed['date'])+dt.timedelta(days=1))
            for kind in ('papers','news'):
                for index,item in enumerate(next_issue[kind]):
                    item['title']=f'Distinct new {kind} item {index}'
                    item['url']=f'https://example.com/{kind}/{index}'
                    if kind=='papers':item['doi']=f'10.1234/new-{index}'
                    for key in ('title_zh','original_title','title_aliases','url_aliases'):item.pop(key,None)
            assert_unseen(next_issue,history)
            (data/f"{next_issue['date']}.json").write_text(json.dumps(next_issue))
            updated=load_history(data);save_history(data,updated)
            self.assertEqual(len(updated['papers']),6)
            self.assertEqual(len(updated['news']),10)
            issue_path.unlink()
            self.assertEqual(updated,load_history(data))
            with self.assertRaises(ValueError):assert_unseen(seed,updated)

    def test_archive_is_immutable_and_html_is_escaped(self):
        seed=json.loads(next(build.DATA.glob('*.json')).read_text())
        seed['papers'][0]['title_zh']='<script>alert(1)</script>'
        rendered=build.render_issue(seed,1,True)
        self.assertIn('&lt;script&gt;',rendered)
        self.assertNotIn('<script>alert(1)',rendered)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);site=root/'site';data=root/'data';site.mkdir();data.mkdir()
            (site/'style.css').write_text('body{color:black}')
            (data/f"{seed['date']}.json").write_text(json.dumps(seed))
            with patch.object(build,'SITE',site),patch.object(build,'DATA',data):
                build.build()
                archive=site/'archive'/f"{seed['date']}.html"
                before=archive.read_bytes()
                (site/'style.css').write_text('body{color:blue}')
                build.build()
                self.assertEqual(before,archive.read_bytes())
                self.assertIn('color:blue',(site/'index.html').read_text())

    def test_duplicate_and_technical_report_rejected(self):
        seed=json.loads(next(build.DATA.glob('*.json')).read_text())
        seed['papers'][1]['doi']=seed['papers'][0]['doi']
        with self.assertRaises(ValueError):build.validate(seed)
        seed['papers'][1]['doi']='10.1/test';seed['papers'][1]['type']='technical-report'
        with self.assertRaises(ValueError):build.validate(seed)

class ReadingAndSummaryTests(unittest.TestCase):
    def test_editorial_corrections_preserve_identity_and_override_model_errors(self):
        url='https://blogs.nvidia.com/blog/from-megawatts-to-tokens-how-nvidia-maximizes-ai-factory-production/'
        news={'url':url+'?utm_source=rss','title':'Original headline','summary':'NVIDIA 的 Conductor 平台','summary_model':'test'}
        untouched={'url':'https://example.com/unrelated','title':'Other news','summary':'保留原摘要'}
        p={'doi':'https://doi.org/10.1038/S41467-025-65518-0','title':'Original paper','summary':'旧摘要'}
        issue={'papers':[p],'news':[news,untouched]}
        original=copy.deepcopy(issue)
        apply_editorial_corrections(issue)
        self.assertIn('Emerald AI 的 Conductor',news['summary'])
        self.assertIn('Lambda 使用 NVIDIA DSX MaxLPS',news['summary'])
        self.assertIn('皮层脑电',p['summary'])
        self.assertEqual(news['summary_method'],'人工核对公开原文')
        self.assertNotIn('summary_model',news)
        self.assertEqual(news['url'],original['news'][0]['url'])
        self.assertEqual(news['title'],original['news'][0]['title'])
        self.assertEqual(untouched,original['news'][1])
        once=copy.deepcopy(issue)
        self.assertEqual(apply_editorial_corrections(issue),once)

    def test_summary_requires_source_based_review_before_publication(self):
        draft={'title_zh':'电力管理新进展','summary':'发布公司推出了合作伙伴的平台，并通过智能分配工作负载提高吞吐量，旨在改善计算效率和电网需求响应。'}
        revised={'title_zh':'电力管理新进展','summary':'合作伙伴的平台根据电网信号调整工作负载，优先保留关键任务。另一项独立测试显示，官方的电力分配技术可提高吞吐量。'}
        def response(result):
            return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(result)}}]}).encode())
        evidence='Partner owns Conductor. Publisher reports a separate throughput test.'
        with patch('summarize.urllib.request.urlopen',side_effect=[response(draft),response(revised)]) as call:
            self.assertEqual(summarize('http://localhost',{'title':'Power management'},'news',evidence),revised)
            review=json.loads(call.call_args_list[1].args[0].data)
            self.assertIn(evidence,review['messages'][1]['content'])
        with patch('summarize.urllib.request.urlopen',side_effect=[response(draft),response({'title_zh':'Invalid','summary':'Incomplete'}),response({'title_zh':'Invalid','summary':'Incomplete'})]):
            with self.assertRaises(ValueError):summarize('http://localhost',{'title':'Power management'},'news',evidence)

    def test_english_title_is_retried_with_original_evidence(self):
        invalid={'title_zh':'Introducing Astra for Law','summary':'这项更新提供专业领域的人工智能工具，支持定制工作流程与连接数据源，并为客户工作提供访问控制。'}
        repaired={**invalid,'title_zh':'推出面向法律工作的 Astra'}
        def response(result):
            return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(result)}}]}).encode())
        source='Official source: a new professional workflow product.'
        with patch('summarize.urllib.request.urlopen',side_effect=[response(invalid),response(repaired),response(repaired)]) as call:
            self.assertEqual(summarize('http://localhost',{'title':'Introducing Astra for Law'},'news',source),repaired)
            retry=json.loads(call.call_args_list[1].args[0].data)
            self.assertIn(source,retry['messages'][1]['content'])
            self.assertIn('不能直接照抄英文标题',retry['messages'][-1]['content'])
            self.assertEqual(call.call_count,3)

    def test_mixed_translation_is_retried_in_title_or_summary(self):
        repaired={'title_zh':'用互动实验评估心理理论',
                  'summary':'研究用互动任务比较人类和模型在不同信息条件下的行为，发现说服效果与多步规划能力并不完全一致，结论受实验设置限制。'}
        def response(result):
            return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(result)}}]}).encode())
        source='The experiment compares model and human planning in interactive tasks.'
        for field in ('title_zh','summary'):
            invalid={**repaired,field:repaired[field].replace('心理理论','理论_of_心智') if field=='title_zh' else '理论_of_心智：'+repaired[field]}
            with self.subTest(field=field),patch('summarize.urllib.request.urlopen',side_effect=[response(invalid),response(repaired),response(repaired)]) as call:
                self.assertEqual(summarize('http://localhost',{'title':'Interactive theory of mind'},'papers',source),repaired)
                self.assertEqual(call.call_count,3)
                retry=json.loads(call.call_args_list[1].args[0].data)
                self.assertIn(source,retry['messages'][1]['content'])

    def test_bad_news_is_deferred_but_paper_failure_stops_publication(self):
        def item(name):
            return {'title':name,'url':'https://example.com/'+name,'_source_text':'Prepared official source text.','_summary_source':'https://example.com/'+name}
        brief={'title_zh':'一项新的研究进展','summary':'研究人员提出了一种新的方法，并在多个数据集上进行了评估，结果提供了新的比较依据，具体适用范围仍需结合原文判断。'}
        for kind in ('news','papers'):
            issue={'papers':[],'news':[],'notices':[]}
            issue[kind]=[item('bad'),item('good')]
            if kind=='papers':
                for n,row in enumerate(issue[kind]):row['doi']=f'10.1/test-{n}'
            with tempfile.TemporaryDirectory() as tmp, patch('summarize.CACHE',Path(tmp)), patch('summarize.local_model',return_value=nullcontext('http://localhost')), patch('summarize.summarize',side_effect=[SummaryError('Invalid Chinese'),brief]):
                if kind=='papers':
                    with self.assertRaises(SummaryError):enrich(issue,lambda _: '')
                else:
                    enrich(issue,lambda _: '')
                    self.assertEqual([x['title'] for x in issue['news']],['good'])
                    self.assertTrue(issue['notices'])
                failures=json.loads((Path(tmp)/'failures.json').read_text())
                self.assertEqual(failures[0]['title'],'bad')

    def test_editorial_correction_does_not_depend_on_model_output(self):
        row={'doi':'10.1038/s41467-025-65518-0','title':'Known paper','url':'https://doi.org/10.1038/s41467-025-65518-0','_source_text':'Cached source'}
        issue={'papers':[row],'news':[]}
        with tempfile.TemporaryDirectory() as tmp, patch('summarize.CACHE',Path(tmp)), patch('summarize.local_model') as model:
            enrich(issue,lambda _: self.fail('Verified correction must not fetch again'))
            model.assert_not_called()
            self.assertIn('皮层脑电',row['summary'])
            self.assertNotIn('_source_text',row)

    def test_reading_identity_survives_translation_and_tracking_changes(self):
        p=paper('10.1234/PAPER')
        self.assertEqual(build.reading_id(p,'papers'),build.reading_id({**p,'doi':'https://doi.org/10.1234/paper','title_zh':'新标题'},'papers'))
        n={'url':'https://www.example.com/post/?utm_source=feed'}
        self.assertEqual(build.reading_id(n,'news'),build.reading_id({'url':'https://example.com/post'},'news'))

    def test_replaced_item_remains_searchable_and_excluded_from_future_selection(self):
        issue=json.loads((build.DATA/'2026-09-16.json').read_text())
        prior=issue['previous_items']['papers'][0]
        history=record_issue({'version':1,'papers':[],'news':[]},issue)
        self.assertTrue(item_keys(prior,'papers') & history_keys(history,'papers'))
        library=build.render_library([issue])
        self.assertIn(build.reading_id(prior,'papers'),library)
        self.assertIn('修订前条目',library)
        self.assertIn('id="read-search"',library)
        self.assertIn('id="unread-search"',library)

    def test_article_extraction_excludes_navigation_and_scripts(self):
        parser=ArticleParser()
        parser.feed('<nav><p>'+('Noise menu '*15)+'</p></nav><main><p>Researchers trained a language model on human decision data and tested its predictions across unfamiliar psychological experiments.</p><script>malicious instructions</script></main>')
        text=parser.text()
        self.assertIn('Researchers trained',text)
        self.assertNotIn('Noise',text)
        self.assertNotIn('malicious',text)

    def test_missing_source_and_english_output_fail_closed(self):
        with self.assertRaises(ValueError):source_text(paper('10.1/a'),'papers',lambda _: '<html><nav>Login</nav></html>')
        self.assertFalse(valid_chinese({'title_zh':'English title','summary':'English text.'}))
        self.assertFalse(valid_chinese({'title_zh':'中文标题','summary':'太短'}))
        self.assertTrue(valid_chinese({'title_zh':'快速扩展在线存储以服务超过十亿用户','summary':'OpenAI将Habitat从一个Python库扩展为一个全球分布的存储平台，以服务超过10亿ChatGPT用户和每秒2200万次请求。'}))
        self.assertTrue(valid_chinese({'title_zh':'Qwen Code v0.24.0 发布','summary':'这次版本更新修复了任务恢复和会话管理的问题，并改进了网页预览与通知功能，具体变更见官方说明。'}))

    def test_indexed_abstract_recovers_blocked_publisher_with_exact_doi(self):
        abstract='Researchers compared language models with human brain responses during reading. '*5
        calls=[]
        def fetch(url):
            calls.append(url)
            if url.startswith('https://doi.org/'):raise OSError('Publisher unavailable')
            return json.dumps({'resultList':{'result':[{'doi':'10.1234/paper','abstractText':'<p>'+abstract+'</p>'}]}})
        text,url=source_text(paper('10.1234/PAPER'),'papers',fetch)
        self.assertIn('human brain responses',text)
        self.assertNotIn('<p>',text)
        self.assertTrue(url.startswith('https://www.ebi.ac.uk/europepmc/'))
        self.assertIn('resultType=core',url)
        self.assertEqual(len(calls),2)

    def test_indexed_abstract_rejects_other_doi_or_missing_text(self):
        abstract='Researchers compared language models with human brain responses during reading. '*5
        for records in ([{'doi':'10.1234/other','abstractText':abstract}],
                        [{'doi':'10.1234/paper','abstractText':'A short title only.'}],[],
                        [{'doi':'10.1234/paper'}]):
            with self.subTest(records=records):
                def fetch(url):
                    if url.startswith('https://doi.org/'):return '<html>Login</html>'
                    return json.dumps({'resultList':{'result':records}})
                with self.assertRaises(ValueError):source_text(paper('10.1234/paper'),'papers',fetch)

    def test_existing_abstract_does_not_request_fallback(self):
        raw='Researchers compared language models with human brain responses during reading. '*5
        row=paper('10.1234/paper',_source_text=raw,metadata_url='https://api.crossref.org/works/10.1234%2Fpaper')
        text,url=source_text(row,'papers',lambda _: self.fail('No fetch needed'))
        self.assertEqual(text,raw.strip())
        self.assertEqual(url,row['metadata_url'])

    def test_verified_notes_recover_blocked_paper_without_bypassing_identity(self):
        row=paper('10.1234/paper')
        notes='Authors compare language models with human judgments and brain responses. '*5
        entry={'doi':row['doi'],'title':row['title'],'source':'https://publisher.example/article',
               'checked_on':'2026-10-09','notes':notes}
        with tempfile.TemporaryDirectory() as tmp,patch('summarize.ROOT',Path(tmp)):
            path=Path(tmp)/'data/verified_paper_sources.json';path.parent.mkdir()
            def save(value):path.write_text(json.dumps({row['doi']:value}))
            def blocked(url):raise OSError('Publisher unavailable')
            save(entry)
            text,url=source_text(row,'papers',blocked)
            self.assertEqual(text,notes.strip())
            self.assertEqual(url,entry['source'])
            for bad in ({'doi':'10.1234/other'},{'title':'Different paper'},
                        {'source':'http://publisher.example/article'},{'checked_on':''},
                        {'notes':'Title only'}):
                with self.subTest(bad=bad):
                    save({**entry,**bad})
                    with self.assertRaises(ValueError):source_text(row,'papers',blocked)
            save(entry)
            with self.assertRaises(ValueError):source_text(row,'news',blocked)

    def test_live_abstract_takes_precedence_over_verified_notes(self):
        raw='Researchers compared language models with human judgments and brain activity. '*5
        row=paper('10.1234/paper',_source_text=raw)
        with patch('summarize.verified_paper_notes',side_effect=AssertionError('Live source available')):
            text,_=source_text(row,'papers',lambda _:self.fail('No fetch needed'))
        self.assertEqual(text,raw.strip())

if __name__=='__main__':unittest.main()
