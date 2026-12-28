"""Fetch public scholarly metadata and official AI company sources. No API key needed.

Selection is deterministic and auditable; it does not claim to read full papers.
Run --dry-run to exercise the real pipeline without changing the published issue.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import datetime as dt
from email.utils import parsedate_to_datetime
import gzip
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from build import ROOT, DATA, build, validate
from history import item_keys, load_history, history_keys, assert_unseen, canonical_doi, canonical_url
from summarize import enrich, source_text, apply_editorial_corrections, verified_paper_notes

TZ = ZoneInfo('Asia/Shanghai')
USER_AGENT = 'daily_news/1.0 (+https://github.com/wdqqdw/daily_news)'
CROSSREF_SLOTS = threading.BoundedSemaphore(2)
BAD_TITLE = re.compile(r'(^|\b)(correction|corrigendum|erratum|retraction|retracted|editorial|commentary|perspective(?!-dependent\b)|review|survey(?!\s+data\b)|meta.analysis|bibliometric|technical report|system card|model card|study protocol|conceptual analysis|consensus (?:statement|update)|nomenclature for|concise guide to pharmacology|guidelines?|reply to|comment on|news and views)(\b|:)', re.I)
# A foundation model can be a vision model (e.g. BrainIAC), not an LLM.
LLM = re.compile(r'\b(large language model\w*|language model\w*|LLMs?|GPT[ -]?\d|ChatGPT)\b', re.I)
HUMAN = re.compile(r'\b(human\w*|cogni\w*|behavio\w*|psycholog\w*|theory of mind|mentaliz\w*|mental states?|beliefs?|personality|social cognition|brain\w*|neural|neuronal|decision.making)\b', re.I)
COGNITION = re.compile(r'\b(cogni\w*|memory|thinking|emotion structures?|continual learning|(?:social|everyday) norms?|behavio\w*|psycholog\w*|theory of mind|mentaliz\w*|mental states?|beliefs?|personality|brain\w*|hippocamp\w*|neuronal|decision.making|social science experiments?|human(?:.like)? (?:(?:object )?concepts?|visual representations?|choices?|(?:economic )?preferences?|intentions?|emotions?|empathy))\b', re.I)
# Sentence processing and compositional language structure qualify only with
# humans in the title, an AI method and an actual human comparison in the source.
LANGUAGE_COGNITION = re.compile(r'\b(?:sentence (?:representations?|processing|comprehension)|compositional language structure)\b', re.I)
HUMAN_JUDGEMENT = re.compile(r'\bhuman (?:(?:perceptual|emotional|social|moral)[,\s]+(?:and\s+)?)*judg(?:e)?ments?\b', re.I)
HUMAN_SOCIAL_REACTION = re.compile(r'\bhuman (?:social media|online) reactions?\b', re.I)
MODELLING = re.compile(r'\b(predict\w*|simulat\w*|model\w*|understand\w*|theory of mind|mentaliz\w*|represent\w*|align\w*|cogni\w*|reason\w*|beliefs?)\b', re.I)
AI = re.compile(r'\b(artificial intelligence|machine learning|deep learning|neural network\w*|transformer\w*|AI|computational model\w*)\b', re.I)
PERSON_TARGET = re.compile(r'\b(human(?:.like)? (?:(?:object )?concepts?|visual representations?|cogni\w*|behavio\w*|reason\w*|brain\w*|language|choices?|(?:economic )?preferences?|decisions?|emotions?|empathy)|cogni\w*|psycholog\w*|theory of mind|mental states?|beliefs?|personality|neuronal|neural (?:datasets?|responses?|activity)|brain.guided|social behavio\w*|social science experiments?|(?:social|everyday) norms?)\b', re.I)
HUMAN_SUBJECT_TITLE = re.compile(r'\b(humans?|people|psycholog\w*|brain\w*|neuronal|personality|theory of mind|social science experiments?)\b',re.I)
MODEL_PERSONALITY = re.compile(r'\b(?:(?:models?|chatbots?|agents?|LLMs?|AI)\s+personalit(?:y|ies)|personalit(?:y|ies)\s+(?:of|in)\s+(?:large language models?|LLMs?|AI|chatbots?)|(?:language models?|LLMs?|chatbots?)\s+(?:display|exhibit|show)\s+(?:human.like\s+)?(?:social desirability bias(?:es)?|personality traits))\b',re.I)
NSC = re.compile(r'^(Nature(?:\s+.+)?|Science(?:\s+.+)?|Cell(?:\s+.+)?)$', re.I)
NSC_PUBLISHERS = re.compile(r'springer|nature|american association for the advancement|elsevier|cell press', re.I)
ESTABLISHED_PUBLISHERS = re.compile(r'springer|nature|elsevier|wiley|american association for the advancement|cell press|american (?:chemical|physical|psychological) society|royal society|national academy of sciences|oxford|cambridge|association for computing machinery|ieee|iop publishing|sage|frontiers|public library of science|plos|massachusetts medical society|american medical association|bmj|aps', re.I)
THEORY_ONLY = re.compile(r'middle.range theoretical framework|synthesi[sz]ing .*theor|proposes? a research agenda|conceptual (?:analysis|framework|argument)|discussion framework|open forum (?:paper|contribution)|narrative review|systematic review|\b(?:this|our) (?:comprehensive |scoping |narrative |systematic )?review\b', re.I)
NON_RESEARCH_TYPE = re.compile(r'review|editorial|comment|perspective|news|letter|preprint|retract|technical[ -]report',re.I)
HUMAN_DATA = re.compile(r'\b(participants?|subjects?|patients?|respondents?|volunteers?|fMRI|EEG|ECoG|electrocorticograph\w*|magnetic resonance|neural (?:datasets?|responses?|activity)|brain (?:recordings?|activity|responses?)|human (?:behavio\w*|choices?|decisions?|ratings?|judg\w*|performance|memory|(?:reaction|response|reading) times?))\b',re.I)
MODEL_SUBJECTS = re.compile(r'\b(?:LLMs?|language models?)\)?\s+as (?:test )?subjects\b',re.I)
SIMULATED_HUMAN_REFERENCES = re.compile(r'\b(?:simulat(?:es?|ed|ing)|proxies for|substitutes for)\s+(?:data from\s+)?human\s+(?:participants?|subjects?|respondents?)\b',re.I)
BOT_SOCIETY = re.compile(r'\b(?:simulated (?:online )?societ(?:y|ies)|artificial societ(?:y|ies)) of (?:AI )?(?:chatbots?|agents?)\b',re.I)
OBSERVED_HUMANS = re.compile(r'\b(?:human (?:participants?|subjects?|respondents?|data|ratings?|responses?)|(?:data|observations|ratings|responses) (?:from|of) (?:real |actual )?(?:humans?|people)|fMRI|EEG|ECoG)\b',re.I)
LLM_REPORTING_ONLY = re.compile(r'\b(?:generat\w* (?:clinical.style |clinical )?(?:summaries|reports) based on model outputs|LLM.based (?:reporting|interpretation) layer)\b',re.I)
BRAIN_TUMOR = re.compile(r'\b(?:brain tumou?rs?|gliomas?|meningiomas?|pituitary tumou?rs?)\b',re.I)
DIAGNOSTIC_TASK = re.compile(r'\b(?:classif\w*|detect\w*|segment\w*|grading|grade|diagnos\w*)\b',re.I)

def observed_migration_data(text):
    return bool(re.search(r'\bmigration flows?\b',text,re.I)
                and re.search(r'\bofficial statistics\b',text,re.I)
                and re.search(r'\bcensus(?:.based)?\b',text,re.I)
                and not re.search(r'\b(?:synthetic|simulated) (?:census|official statistics|migration(?: flow)? data)\b',text,re.I))

def human_research_source(text):
    # Simulated participants and model proxies are not evidence of human data.
    # Keep the rest of the abstract so genuine human comparisons can qualify.
    text = SIMULATED_HUMAN_REFERENCES.sub('',text)
    # A bot population plus background mentions of human behaviour is not a
    # human comparison. Require observed human data for these simulations.
    if BOT_SOCIETY.search(text) and not OBSERVED_HUMANS.search(text):return False
    # Human studies may describe samples and diaries without saying "participants".
    sampled_self_reports = re.search(r'\b(?:samples?|participants?)\b',text,re.I) and re.search(r'\b(?:self.report measures|daily (?:video )?diaries|ecological momentary assessment)\b',text,re.I)
    human_dataset = re.search(r'\bdatasets? (?:of|from) humans?\b',text,re.I)
    # Some abstracts identify a newly collected human benchmark and leave
    # participant counts to the methods. A generic benchmark mention is not enough.
    gathered_human_benchmark = re.search(r'\bnewly (?:gathered|collected) (?:adult )?human benchmark\b',text,re.I)
    # Published human norm datasets can identify their samples by N without
    # repeating "participants". A mere mention of conceptual norms is not data.
    sampled_human_norms = re.search(r'\bhumans?\s*\([^)]*\bnorms\b[^)]*\bN\s*=\s*[1-9][\d,]*',text,re.I)
    # Observed online debate records also contain human beliefs and choices;
    # these studies need not call the people in their corpus "participants".
    user_debate_data = re.search(r'\b(?:online )?user (?:debate|discussion) data\b',text,re.I)
    recorded_human_dialogue = (re.search(r'\brecorded human responses\b',text,re.I)
                               and re.search(r'\btranscripts\b',text,re.I))
    return bool((HUMAN_DATA.search(text) or sampled_self_reports or human_dataset or gathered_human_benchmark or sampled_human_norms or user_debate_data or recorded_human_dialogue or observed_migration_data(text)) and not MODEL_SUBJECTS.search(text))

def clean(text):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'</?[A-Za-z][^>]*>|<!--.*?-->', ' ', text or ''))).strip()

def excerpt(text, words=24):
    """Short attributed extracts only; never republish full abstracts or news posts."""
    text = clean(text)
    parts = text.split()
    if len(parts) > words:
        return ' '.join(parts[:words]) + '…'
    return text[:140] + ('…' if len(text) > 140 else '')

def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent':USER_AGENT, 'Accept':'application/json, application/xml, text/html;q=0.9, */*;q=0.8'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=35) as r:
                body = r.read(12_000_000)
                # Some feeds gzip responses even without Accept-Encoding.
                # Decode the bytes before treating RSS/HTML as UTF-8 text.
                if body.startswith(b'\x1f\x8b'):
                    body = gzip.decompress(body)
                return body.decode('utf-8', errors='replace')
        except urllib.error.HTTPError as error:
            if attempt == 3:raise
            delay=2 ** attempt
            if error.code == 429:
                retry=error.headers.get('Retry-After','') if error.headers else ''
                try:delay=float(retry)
                except ValueError:
                    try:delay=parsedate_to_datetime(retry).timestamp()-time.time()
                    except (ValueError,TypeError,OverflowError):delay=10 * 2 ** attempt
                delay=max(10,min(delay,60))
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def crossref(query, today, days=730, rows=120, sort=None):
    params = {'filter':f'type:journal-article,from-pub-date:{today-dt.timedelta(days=days)},until-pub-date:{today}', 'rows':rows,
              'select':'DOI,title,subtitle,author,container-title,publisher,published-online,published-print,published,issued,type,is-referenced-by-count,abstract,update-to'}
    if query:
        params['query.title'] = query
    if sort:
        params.update({'sort':sort,'order':'desc'})
    url = 'https://api.crossref.org/works?' + urllib.parse.urlencode(params)
    with CROSSREF_SLOTS:
        items = json.loads(fetch(url))['message']['items']
    return [p for x in items if (p := normalize_work(x, today))]

def normalize_work(x, today):
    title = clean(' '.join(x.get('title', [])))
    subtitle = clean(' '.join(x.get('subtitle', [])))
    if x.get('type') != 'journal-article' or not x.get('DOI') or not title or BAD_TITLE.search(title+' '+subtitle):
        return None
    if any(u.get('type') in ('retraction','withdrawal') for u in x.get('update-to', [])):
        return None
    dates = []
    online = None
    for k in ('published-online','published-print','published','issued'):
        parts = x.get(k,{}).get('date-parts',[[]])[0]
        if len(parts) == 3:
            try:
                date = dt.date(*parts)
                dates.append(date)
                if k == 'published-online':online = date
            except (TypeError, ValueError): pass
    if not dates:
        return None  # Do not invent a publication day from a year/month alone.
    # Volume/issue metadata can use the first of the month before the article
    # appeared. Prefer a complete, explicit online publication date.
    published = online or min(dates)
    if published > today:
        return None
    journal = clean(' '.join(x.get('container-title',[])))
    # PNAS is a research journal despite 'Proceedings' in its full name.
    is_pnas = (journal.casefold() in {'proceedings of the national academy of sciences',
                                    'proceedings of the national academy of sciences of the united states of america'}
               and canonical_doi(x['DOI']).startswith('10.1073/pnas.'))
    # HDSR also publishes original experiments. Its journal name is not an
    # article type; keep title/type/source checks for actual reviews in place.
    is_hdsr = (journal.casefold() == 'harvard data science review'
               and canonical_doi(x['DOI']).startswith('10.1162/99608f92.')
               and x.get('publisher','').casefold() == 'mit press')
    if not journal or (re.search(r'review|abstracts|proceedings|perspectives on|trends in',journal,re.I) and not (is_pnas or is_hdsr)):
        return None
    authors = x.get('author', [])
    author = authors[0].get('family',authors[0].get('name','')) if authors else ''
    citations = int(x.get('is-referenced-by-count',0) or 0)
    return {'type':'journal-article','title':title,'doi':x['DOI'].lower(),'url':'https://doi.org/'+x['DOI'], 'journal':journal,
            'publisher':x.get('publisher',''),'published':str(published),'authors':author+(' et al.' if len(authors)>1 else ''),
            'citations':citations,'abstract':clean(x.get('abstract','')),'metadata_source':'Crossref',
            'metadata_url':'https://api.crossref.org/works/'+urllib.parse.quote(x['DOI'],safe='')}

def europe_pmc_candidates(query, today, seen):
    """Discover abstract-backed records, then verify their DOI and metadata in Crossref."""
    query+=' AND FIRST_PDATE:['+str(today-dt.timedelta(days=730))+' TO '+str(today)+'] AND SRC:MED'
    records=[];failures=[]
    for order in ('sort_date:y','sort_cited:y'):
        url='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode({
            'query':query+' '+order,'format':'json','resultType':'core','pageSize':100})
        try:records.extend(json.loads(fetch(url))['resultList']['result'])
        except (OSError,ValueError,KeyError) as error:
            failures.append(error)
            print('WARNING indexed search '+order+': '+str(error),flush=True)
    if not records and failures:raise failures[-1]
    candidates=[];requested=set()
    for record in records:
        doi=canonical_doi(record.get('doi') or '')
        if not doi or doi in requested or 'doi:'+doi in seen:continue
        types=record.get('pubTypeList',{}).get('pubType',[])
        if any(NON_RESEARCH_TYPE.search(t) for t in types):continue
        abstract=clean(record.get('abstractText',''))
        preview={'title':clean(record.get('title','')),'abstract':abstract,'citations':5}
        # This is only a topic prefilter; the real citation threshold is applied
        # to verified Crossref counts below, never to the preview placeholder.
        if len(abstract.split())<40 or not any(relevant(preview,s) for s in (1,2)):continue
        if not human_research_source(abstract):continue
        requested.add(doi)
        try:
            with CROSSREF_SLOTS:
                work=json.loads(fetch('https://api.crossref.org/works/'+urllib.parse.quote(doi,safe='')))['message']
            paper=normalize_work(work,today)
            if not paper or canonical_doi(paper['doi'])!=doi:continue
            paper['abstract']=abstract
            paper['abstract_source']='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode({
                'query':'DOI:"'+doi+'"','format':'json','resultType':'core','pageSize':1})
            paper['publication_types']=types
            if any(relevant(paper,s) for s in (1,2)):candidates.append(paper)
        except (OSError,ValueError,KeyError) as error:
            print('Skipping unverified indexed DOI '+doi+': '+str(error),flush=True)
        if len(requested)>=25:break
    return candidates

def verified_fulltext_candidates(today, seen):
    """Recover reviewed methods omitted from abstracts, with fresh metadata.

    An explicit discovery flag adds a candidate, never a reserved slot. DOI,
    title, article type, dates, citations and all normal selection gates apply.
    """
    path=ROOT/'data/verified_paper_sources.json'
    if not path.exists():return []
    candidates=[]
    for key,entry in json.loads(path.read_text()).items():
        doi=canonical_doi(key)
        if entry.get('discover') is not True or 'doi:'+doi in seen:continue
        with CROSSREF_SLOTS:
            work=json.loads(fetch('https://api.crossref.org/works/'+urllib.parse.quote(doi,safe='')))['message']
        if canonical_doi(work.get('DOI',''))!=doi:raise ValueError('Verified candidate DOI mismatch: '+doi)
        # Some publishers deposit only an issue month. Recover an exact day only
        # from the separately source-verified first-publication record.
        dated=apply_publication_date_corrections([{'doi':doi}],today)[0]
        if dated.get('published'):
            work=copy.deepcopy(work)
            work['published-online']={'date-parts':[[int(x) for x in dated['published'].split('-')]]}
        paper=normalize_work(work,today)
        if not paper:continue
        if dated.get('published'):paper.update(dated)
        if canonical_doi(paper['doi'])!=doi:raise ValueError('Verified candidate DOI mismatch: '+doi)
        if item_keys(paper,'papers').intersection(seen):continue
        reviewed=verified_paper_notes(paper)
        if not reviewed:raise ValueError('Missing verified candidate notes: '+doi)
        paper['abstract'],paper['abstract_source']=reviewed
        candidates.append(paper)
    return candidates

def merge_paper_sources(papers):
    """Do not let a later empty Crossref row erase an indexed abstract or type."""
    merged={}
    for paper in papers:
        key=canonical_doi(paper['doi'])
        if key not in merged:merged[key]=copy.deepcopy(paper);continue
        current=merged[key]
        if paper.get('abstract_source') or (not current.get('abstract') and paper.get('abstract')):
            current['abstract']=paper['abstract']
            if paper.get('abstract_source'):current['abstract_source']=paper['abstract_source']
        current['publication_types']=sorted(set(current.get('publication_types',[])+paper.get('publication_types',[])))
    return list(merged.values())

def apply_editorial_exclusions(pool):
    """Apply source-verified, slot-specific exclusions missed by title rules."""
    path = ROOT/'data/paper_exclusions.json'
    exclusions = json.loads(path.read_text()) if path.exists() else {}
    for paper in pool:
        entry = exclusions.get(canonical_doi(paper['doi']))
        if entry is None:continue
        slots = entry.get('slots',[])
        if not slots or any(s not in (1,2,3) for s in slots) or not entry.get('reason') or not entry.get('source','').startswith('https://'):
            raise ValueError('Invalid editorial exclusion: '+paper['doi'])
        paper['_excluded_slots'] = sorted(set(paper.get('_excluded_slots',[])+slots))
    return pool

def apply_publication_date_corrections(pool, today):
    """Use verified first-publication dates before age filtering and ranking."""
    path=ROOT/'data/publication_dates.json'
    corrections=json.loads(path.read_text()) if path.exists() else {}
    for paper in pool:
        entry=corrections.get(canonical_doi(paper['doi']))
        if entry is None:continue
        date=dt.date.fromisoformat(entry['published'])
        if date>today or not entry.get('source','').startswith('https://'):
            raise ValueError('Invalid publication date correction: '+paper['doi'])
        paper['published']=str(date)
        paper['publication_date_source']=entry['source']
    return pool

def is_nsc(p):
    # Exclude e.g. Science of the Total Environment and unrelated Cell journals.
    j = p['journal'].lower()
    valid = j == 'nature' or j.startswith('nature ') or j in {
        'science','science advances','science robotics','science immunology',
        'science signaling','science translational medicine','cell','cell reports',
        'cell reports medicine','cell reports physical science','cell reports methods',
        'cell systems','cell metabolism','cell stem cell','cell chemical biology',
        'cell genomics','cell host & microbe','cell host and microbe'}
    return valid and bool(NSC_PUBLISHERS.search(p.get('publisher','')))

def relevant(p, slot):
    title = p['title']
    if slot in p.get('_excluded_slots',[]):return False
    if BAD_TITLE.search(title): return False
    if any(NON_RESEARCH_TYPE.search(t) for t in p.get('publication_types',[])):return False
    if slot in (1,2) and MODEL_PERSONALITY.search(title):return False
    # Tumor image classification is not a study of cognition or neural function;
    # background mentions of the human brain must not qualify it for these slots.
    if slot in (1,2) and BRAIN_TUMOR.search(title) and DIAGNOSTIC_TASK.search(title):return False
    if THEORY_ONLY.search(p.get('abstract','')):return False
    # Natural conversation is human language cognition. For this additional
    # title route, require observed human recordings rather than model activity.
    conversation_source = SIMULATED_HUMAN_REFERENCES.sub('',p.get('abstract','')[:1200])
    human_conversation = (re.search(r'\bneural dynamics of human conversation\b',title,re.I)
                          and OBSERVED_HUMANS.search(conversation_source)
                          and human_research_source(conversation_source))
    # Conceptual representations can be measured empirically. Require observed
    # human comparisons so conceptual frameworks and synthetic subjects stay out.
    human_concepts = (re.search(r'\bhuman(?:.like)? conceptual representations?\b',title,re.I)
                      and OBSERVED_HUMANS.search(conversation_source)
                      and human_research_source(conversation_source))
    # Subjective well-being and human imitation are behavioural research too.
    # These title routes require observed human comparisons, not synthetic agents.
    observed_comparison = (OBSERVED_HUMANS.search(conversation_source)
                           and human_research_source(conversation_source))
    # Narrative boundaries model human event perception when checked against
    # observed annotations, rather than model-generated labels alone.
    human_event_segmentation = (re.search(r'\bnarrative events?\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\bevent boundaries\b',conversation_source,re.I)
                                and re.search(r'\bhuman annotations\b',conversation_source,re.I)
                                and re.search(r'\bconsensus\b',conversation_source,re.I)
                                and LLM.search(title+' '+conversation_source))
    human_affect = re.search(r'\bhuman (?:well[ -]?being|happiness|affects?)\b',title,re.I) and observed_comparison
    human_imitation = re.search(r'\bTuring.like tests?\b',title,re.I) and observed_comparison
    # Language prediction can compare models with human ratings and gaze.
    # This route needs observed people, not just a language-model benchmark.
    human_language_prediction = re.search(r'\b(?:language|word) prediction\b',title,re.I) and observed_comparison
    # Judging empathic communication studies social understanding even when
    # the title omits "human". Require actual human comparison ratings.
    empathic_judgement = re.search(r'\bjudg\w* empathic communication\b',title,re.I) and observed_comparison
    # Moral stereotyping can estimate people's values even without 'human' in
    # the title. Require real comparison data and explicit value estimation.
    human_moral_estimation = (re.search(r'\bmoral stereotyping\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bmoral values?\b',conversation_source,re.I)
                              and re.search(r'\b(?:estimat\w*|predict\w*|simulat\w*)\b',conversation_source,re.I))
    # Lexical organization is language cognition when tested against real people.
    human_lexical = re.search(r'\blexical organi[sz]ation\b',title,re.I) and observed_comparison
    # Constituent-boundary experiments test LLM predictions of human language
    # processing even without "human" in the title. Require recorded neural
    # responses and a surprisal comparison, not model-only token prediction.
    constituent_prediction = (re.search(r'\bconstituent.constrained word prediction\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\b(?:magnetoencephalography|electrocorticography|MEG|ECoG)\b',conversation_source,re.I)
                              and re.search(r'\bsurprisal\b',conversation_source,re.I)
                              and LLM.search(conversation_source))
    # Empathy and humanness ratings need actual writers and independent human
    # evaluators; model self-ratings are not a human comparison.
    advice_empathy = (re.search(r'\bperceived humanness\b',title,re.I)
                      and re.search(r'\bempathy\b',title,re.I)
                      and re.search(r'\brelationship advice\b',title,re.I)
                      and observed_comparison
                      and re.search(r'\bhuman writers\b',conversation_source,re.I)
                      and re.search(r'\bhuman (?:raters|ratings)\b',conversation_source,re.I)
                      and re.search(r'\bcompar\w*\b',conversation_source,re.I)
                      and LLM.search(title+' '+conversation_source))
    if slot == 1 and advice_empathy:return True
    if slot == 1:
        # An LLM narrating another model's predictions does not model people.
        if LLM_REPORTING_ONLY.search(p.get('abstract','')):return False
        # Require cognition/people in title, LLM signal in title or abstract.
        text = title+' '+p.get('abstract','')[:1200]
        # Matched personas model individuals only when the study compares
        # their questionnaire answers with observed responses from people.
        matched_personas = (re.search(r'\bparticipant.matched\b',title,re.I)
                            and re.search(r'\b(?:personas?|survey data)\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bhuman participants\b',conversation_source,re.I)
                            and re.search(r'\bquestionnaires?\b',conversation_source,re.I)
                            and re.search(r'\b(?:within.pair|individual.level)\b',conversation_source,re.I)
                            and re.search(r'\bcompar(?:ed|ing|es)\b',conversation_source,re.I))
        if matched_personas and LLM.search(text):return True
        # Reverse Turing studies evaluate models' judgments of human responses.
        # Require a comparison with real human participants and model respondents.
        reverse_turing = (re.search(r'\breverse turing tests?\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bhuman participants\b',conversation_source,re.I)
                          and re.search(r'\b(?:AI participants|model respondents)\b',conversation_source,re.I)
                          and re.search(r'\b(?:judg\w*|evaluat\w*)\b',conversation_source,re.I)
                          and re.search(r'\b(?:compar\w*|probabilit\w*)\b',conversation_source,re.I))
        if reverse_turing and LLM.search(text):return True
        # Compare human and model strategy choices in controlled tasks.
        solution_bias = (re.search(r'\badditive and subtractive solution strategies\b',title,re.I)
                         and observed_comparison
                         and re.search(r'\bhuman participants\b',conversation_source,re.I)
                         and re.search(r'\bexperiments?\b',conversation_source,re.I)
                         and re.search(r'\b(?:addition|additive) bias\b',conversation_source,re.I)
                         and re.search(r'\bsolution efficiency\b',conversation_source,re.I)
                         and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if solution_bias and LLM.search(text):return True
        # Compare model predictions with EEG measurements of human reading.
        # Simulated signals or model-only priming tests are insufficient.
        structural_priming = (re.search(r'\b(?:syntactic|structural) priming\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bEEG (?:cortical )?(?:responses?|recordings?|signals?|data)\b[^.!?]{0,90}\b(?:from|in|of) (?:[\d,]+ )?human participants\b',conversation_source,re.I)
                              and re.search(r'\bsurprisal\b',conversation_source,re.I)
                              and re.search(r'\b(?:reading|comprehension)\b',conversation_source,re.I)
                              and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if structural_priming and LLM.search(text):return True
        # Context-sensitive moderation judgments can reveal how models approximate
        # people's social evaluations when tested against actual human ratings.
        contextual_judgment = (re.search(r'\bcontext.sensitive hate speech evaluations?\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\bconjoint experiments?\b',conversation_source,re.I)
                               and re.search(r'\b(?:human judgments?|human judgements?|human evaluations?)\b',conversation_source,re.I)
                               and re.search(r'\b(?:compar\w*|benchmark\w*)\b',conversation_source,re.I)
                               and LLM.search(text))
        if contextual_judgment:return True
        # Collective dialogue simulation can model social behavior when it is
        # evaluated against authentic conversations and independent human judgments.
        collective_dialogue = (re.search(r'\bcollective turing tests?\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bauthentic human (?:conversations?|discussions?)\b',conversation_source,re.I)
                              and re.search(r'\b(?:human participants|human raters)\b',conversation_source,re.I)
                              and re.search(r'\b(?:identif\w*|distinguish\w*|classif\w*)\b',conversation_source,re.I)
                              and LLM.search(text))
        if collective_dialogue:return True
        # Internal-layer studies can model human language processing even
        # when the title only calls the model human-like. Require measured
        # reading and neural signals, not a model-only similarity analysis.
        internal_language = (re.search(r'\bhuman.like internally\b',title,re.I)
                             and observed_comparison
                             and re.search(r'\binternal layers\b',text,re.I)
                             and re.search(r'\bhuman sentence processing\b',text,re.I)
                             and re.search(r'\b(?:reading times|gaze durations)\b',text,re.I)
                             and re.search(r'\bN400\b',text,re.I))
        if internal_language and LLM.search(text):return True
        if human_event_segmentation:return True
        if constituent_prediction:return True
        # Population common sense is human belief modelling when model
        # agreement distributions are checked against observed respondents.
        common_sense = (re.search(r'\bcommonsense knowledge\b',title,re.I)
                        and observed_comparison
                        and re.search(r'\bhuman (?:beliefs|judgments|judgements)\b',text,re.I)
                        and re.search(r'\b(?:population|distributions?)\b',text,re.I)
                        and re.search(r'\b(?:predict\w*|simulat\w*|correlat\w*|compar\w*)\b',text,re.I))
        if common_sense and LLM.search(text):return True
        # Elicited response distributions model human judgement variation.
        # Require observed people and distributional measures, not AI-only ratings.
        judgement_distributions = (HUMAN_JUDGEMENT.search(title)
                                   and observed_comparison
                                   and re.search(r'\b(?:standard deviations?|response proportions?|response distributions?)\b',text,re.I)
                                   and re.search(r'\b(?:predict\w*|captur\w*|simulat\w*|align\w*)\b',text,re.I))
        if judgement_distributions and LLM.search(text):return True
        # Perspective-dependent gratitude judgments compare social inference
        # from the giver's and receiver's roles against measured human ratings.
        gratitude_judgements = (re.search(r'\bperspective-dependent judg(?:e)?ments? of gratitude\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\bhuman (?:participants?|ratings?)\b',conversation_source,re.I)
                               and re.search(r'\bhelping scenarios?\b',conversation_source,re.I)
                               and re.search(r'\bbenefactor\b',conversation_source,re.I)
                               and re.search(r'\bbeneficiary\b',conversation_source,re.I)
                               and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if gratitude_judgements and LLM.search(title):return True
        # Speciesism tasks compare model judgments with measured human moral
        # attitudes on validated psychological scales and dilemma choices.
        speciesism_comparison = (re.search(r'\bspeciesist bias\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\bhuman participants\b',conversation_source,re.I)
                                and re.search(r'\bspeciesism scale\b',conversation_source,re.I)
                                and re.search(r'\bmoral dilemmas?\b',conversation_source,re.I)
                                and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if speciesism_comparison and LLM.search(title):return True
        # Narrative affect estimates model human experience when validated
        # against measured ratings and neural responses to the same stimuli.
        narrative_affect = (re.search(r'\bhuman affective ratings\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bhuman participants\b',conversation_source,re.I)
                            and re.search(r'\b(?:narrative segments?|narratives?)\b',conversation_source,re.I)
                            and re.search(r'\b(?:hedonic valence|arousal)\b',conversation_source,re.I)
                            and re.search(r'\bfMRI\b',conversation_source,re.I)
                            and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if narrative_affect and LLM.search(title):return True
        # Emotion geometry qualifies when models predict measured human ratings
        # and neural activity, not just emotions generated by other models.
        emotion_geometry = (re.search(r'\bgeometry of abstract emotion\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bhuman ratings\b',text,re.I)
                            and re.search(r'\b(?:fMRI|functional magnetic resonance imaging)\b',text,re.I)
                            and re.search(r'\b(?:predict\w*|correlat\w*)\b',text,re.I))
        if emotion_geometry and LLM.search(text):return True
        # Population representation is a human-modelling question when real
        # participants evaluate demographic portrayals in empirical studies.
        identity_representation = (re.search(r'\bidentity groups\b',title,re.I)
                                   and observed_comparison
                                   and re.search(r'\bdemographic identities\b',text,re.I)
                                   and re.search(r'\bhuman studies\b',text,re.I)
                                   and re.search(r'\b(?:misportray|flatten)\b',text,re.I))
        if identity_representation and LLM.search(text):return True
        # Learning-state estimates model people when grounded in observed
        # student records and human labels, not synthetic learners alone.
        learning_state = (re.search(r'\blearning.state estimation\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bstudent interaction (?:records|histories)\b',text,re.I)
                          and re.search(r'\bhuman teacher annotations\b',text,re.I)
                          and re.search(r'\bheld.out\b',text,re.I))
        if learning_state and LLM.search(text):return True
        # Questionnaire structure can model human psychopathology. Require
        # empirical human responses rather than model-generated symptom scores.
        psychopathology_structure = (re.search(r'\bstructure of psychopathology\b',title,re.I)
                                      and observed_comparison
                                      and re.search(r'\bquestionnaires?\b',text,re.I)
                                      and re.search(r'\btext embeddings?\b',text,re.I)
                                      and re.search(r'\bempirical (?:data|item|associations)\b',text,re.I))
        if psychopathology_structure and LLM.search(text):return True
        # Sentence-level symptom prediction models a human mental state.
        # Require observed therapy narratives and independent clinical labels.
        mental_status = (re.search(r'\bmental status evaluation\b',title,re.I)
                         and observed_comparison
                         and re.search(r'\bpsychotherapy\b',text,re.I)
                         and re.search(r'\bsymptom\w*\b',text,re.I)
                         and re.search(r'\bexpert (?:clinicians|labels|ratings)\b',text,re.I))
        if mental_status and LLM.search(text):return True
        # Eye-region emotion tests measure social perception. Require real
        # human comparisons and mental-state inference, not model-only scores.
        emotion_recognition = (re.search(r'\bemotion recognition tests?\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\bmental state recognition\b',text,re.I)
                               and re.search(r'\bReading the Mind in the Eyes\b',text,re.I)
                               and re.search(r'\bcompar\w*\b',text,re.I))
        if emotion_recognition and LLM.search(text):return True
        # Facial-emotion recognition tests social perception when evaluated
        # against observed human ratings, not only synthetic image labels.
        human_facial_emotions = (re.search(r'\bhuman facial emotions\b',title,re.I)
                                 and observed_comparison
                                 and re.search(r'\bhuman ratings\b',text,re.I)
                                 and re.search(r'\bground.truth labels\b',text,re.I)
                                 and re.search(r'\bcompar\w*\b',text,re.I))
        if human_facial_emotions and LLM.search(text):return True
        # Aggregate public-opinion estimates model human beliefs when validated
        # against observed respondents, not only synthetic survey participants.
        public_opinion = (re.search(r'\bpublic opinion surveys?\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bresponse distributions\b',text,re.I)
                          and re.search(r'\b(?:compar\w*|evaluat\w*)\b',text,re.I))
        if public_opinion and LLM.search(text):return True
        # Visual search is human attention research when model error patterns
        # are compared with observed people, not only synthetic visual tasks.
        human_visual_search = (re.search(r'\bvisual search\b',title,re.I)
                               and HUMAN_SUBJECT_TITLE.search(title)
                               and observed_comparison
                               and re.search(r'\berror rates?\b',conversation_source,re.I)
                               and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if human_visual_search and LLM.search(text):return True
        # Visual-cognition benchmarks can compare LLMs with observed people
        # without mentioning humans in the title. Require actual judgments
        # and a social-cognition task, not a model-only vision benchmark.
        visual_social_cognition = (re.search(r'\bvisual cognition\b',title,re.I)
                                   and observed_comparison
                                   and re.search(r'\bhuman (?:judgments?|judgements?|ratings?)\b',conversation_source,re.I)
                                   and re.search(r'\bintuitive psychology\b',conversation_source,re.I)
                                   and re.search(r'\bpreferences\b',conversation_source,re.I)
                                   and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if visual_social_cognition and LLM.search(text):return True
        # Social choices are a direct human modelling target. Require observed
        # human decision data rather than a synthetic population alone.
        human_social_decisions = (re.search(r'\bhuman social decisions\b',title,re.I)
                                  and observed_comparison and MODELLING.search(text))
        if human_social_decisions and LLM.search(text):return True
        # Moral decision biases are human-behaviour modelling when the model
        # is explicitly compared with people's measured dilemma responses.
        moral_decision_bias = (re.search(r'\bmoral decision.making\b',title,re.I)
                              and re.search(r'\bcognitive biases?\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bhuman participants\b',conversation_source,re.I)
                              and re.search(r'\bmoral dilemmas?\b',conversation_source,re.I)
                              and re.search(r'\bcompar\w*\b',conversation_source,re.I)
                              and re.search(r'\b(?:omission bias|framing)\b',conversation_source,re.I))
        if moral_decision_bias and LLM.search(title):return True

        # Stated reasons can model human choice when checked against observed decisions.
        verbal_decisions = (re.search(r'\bdecision reasons? in verbal reports?\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bfree.text (?:verbal )?reports?\b',conversation_source,re.I)
                            and re.search(r'\bactual choices?\b',conversation_source,re.I)
                            and re.search(r'\b(?:align\w*|agree\w*|predict\w*)\b',conversation_source,re.I))
        if verbal_decisions and LLM.search(text):return True
        # Recorded therapist responses provide human conversational behaviour.
        # Require a transcript-based comparison, not synthetic therapist agents
        # or a claim that response similarity establishes treatment efficacy.
        therapist_alignment = (re.search(r'\balignment\b',title,re.I)
                               and re.search(r'\bhuman therapists\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\btranscripts\b',conversation_source,re.I)
                               and re.search(r'\b(?:compar\w*|similarity)\b',conversation_source,re.I)
                               and re.search(r'\bconversation context\b',conversation_source,re.I))
        if therapist_alignment and LLM.search(text):return True
        # Speech-based cognitive assessment models people's mental functioning.
        # Require observed recordings and predictive LLM features, not a model
        # that only writes a report or a synthetic-patient benchmark.
        cognitive_speech = (re.search(r'\bcognitive decline detection\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bspeech (?:samples|recordings|data)\b',conversation_source,re.I)
                            and re.search(r'\b(?:extract\w*|deriv\w*)\b',conversation_source,re.I)
                            and re.search(r'\bfeatures\b',conversation_source,re.I)
                            and re.search(r'\bpredict\w* cognitive scores\b',conversation_source,re.I))
        if cognitive_speech and LLM.search(text):return True
        # Color-concept associations model human perceptual knowledge. Require
        # actual human ratings and an estimated association, not color naming alone.
        human_color_concepts = (re.search(r'\bhuman colou?r.concept associations?\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\bhuman ratings\b',conversation_source,re.I)
                                and re.search(r'\bestimat\w*\b',text,re.I))
        if human_color_concepts and LLM.search(text):return True
        # Scoring people's story retellings models human communication ability.
        # Require observed human ratings, not model-generated stories alone.
        human_story_assessment = (re.search(r'\bstory retelling\b',title,re.I)
                                  and re.search(r'\bmain concepts\b',title,re.I)
                                  and observed_comparison
                                  and re.search(r'\bhuman (?:raters|ratings)\b',conversation_source,re.I)
                                  and re.search(r'\b(?:assess\w*|scor\w*|compar\w*)\b',text,re.I))
        if human_story_assessment and LLM.search(text):return True
        # Face impressions model human social judgements, not actual character.
        # Require a comparison with observed human ratings, not synthetic raters.
        face_impressions = (re.search(r'\bface.to.character biases\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bhuman ratings\b',conversation_source,re.I)
                            and re.search(r'\bcompar\w*\b',conversation_source,re.I)
                            and re.search(r'\b(?:competence|trustworthiness)\b',conversation_source,re.I))
        if face_impressions and LLM.search(text):return True
        implicit_associations = (re.search(r'\bimplicit bias\b',title,re.I)
                                 and observed_comparison
                                 and re.search(r'\bimplicit association test\b',conversation_source,re.I)
                                 and re.search(r'\b(?:response|reaction) time\w*\b',conversation_source,re.I)
                                 and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if implicit_associations and LLM.search(text):return True
        # Language-based well-being assessment measures a human mental state.
        # Require observed people and ratings, not chatbot self-reports.
        measured_wellbeing = (re.search(r'\blanguage.based assessments?\b',title,re.I)
                              and re.search(r'\b(?:experienced|subjective) well.being\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\b(?:self.report\w*|ratings?)\b',conversation_source,re.I))
        if measured_wellbeing and LLM.search(text):return True
        # Narrative measures can model people's cognitive and affective states.
        # Require observed interviews and validation against human questionnaires.
        narrative_metrics = (re.search(r'\bnarrative (?:metrics|assessments?)\b',title,re.I)
                             and COGNITION.search(title) and observed_comparison
                             and re.search(r'\b(?:interviews?|narratives?)\b',conversation_source,re.I)
                             and re.search(r'\b(?:questionnaires?|self.report ratings?)\b',conversation_source,re.I)
                             and re.search(r'\b(?:correlat\w*|validat\w*)\b',conversation_source,re.I))
        if narrative_metrics and LLM.search(text):return True
        # Predicting people's online reactions models human behaviour. Require
        # observed people in the source, not only a simulated-agent population.
        reaction_source = SIMULATED_HUMAN_REFERENCES.sub('',p.get('abstract','')[:1200])
        reaction_sample = (OBSERVED_HUMANS.search(reaction_source)
                           or re.search(r'\b(?:participants?|subjects?|respondents?|volunteers?)\b',reaction_source,re.I))
        human_reactions = HUMAN_SOCIAL_REACTION.search(title) and reaction_sample and human_research_source(reaction_source)
        # Modelling human communication also studies people. Require observed
        # human comparison data, rather than a claim about synthetic dialogue.
        human_communication = (re.search(r'\bhuman communication\b',title,re.I)
                               and OBSERVED_HUMANS.search(reaction_source)
                               and human_research_source(reaction_source))
        return bool((COGNITION.search(title) or LANGUAGE_COGNITION.search(title) or human_reactions or human_conversation or human_communication or human_concepts or human_affect or human_imitation or human_language_prediction or empathic_judgement or human_moral_estimation or human_lexical) and (HUMAN_SUBJECT_TITLE.search(title) or empathic_judgement or human_moral_estimation) and (PERSON_TARGET.search(text) or LANGUAGE_COGNITION.search(title) or human_reactions or human_conversation or human_communication or human_concepts or human_affect or human_imitation or human_language_prediction or empathic_judgement or human_moral_estimation or human_lexical) and (MODELLING.search(text) or empathic_judgement or human_moral_estimation or human_lexical) and LLM.search(text))
    if slot == 2:
        text = title + ' ' + p.get('abstract','')[:1400]
        # Human perception of generated faces requires a measured change in
        # participants' performance, including testing on previously unseen faces.
        face_detection = (re.search(r'\btraining humans to detect AI.generated faces\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bhuman participants\b',conversation_source,re.I)
                          and re.search(r'\b(?:pre.post|before and after training)\b',conversation_source,re.I)
                          and re.search(r'\b(?:untrained|unseen) (?:test )?faces\b',conversation_source,re.I)
                          and re.search(r'\baccuracy\b',conversation_source,re.I))
        if face_detection and AI.search(title):return p.get('citations',0)>=5
        # Randomized access to generative AI can measure human creative
        # performance against a control group of people doing the same task.
        creative_tasks = (re.search(r'\bhuman creative tasks?\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bhuman participants\b',conversation_source,re.I)
                          and re.search(r'\b(?:randomi[sz]ed|randomly assigned|randomly selected)\b',conversation_source,re.I)
                          and re.search(r'\bexperiment\b',conversation_source,re.I)
                          and re.search(r'\baccess to (?:ChatGPT|generative AI|LLMs?)\b',conversation_source,re.I)
                          and re.search(r'\bcreative performance\b',conversation_source,re.I))
        if creative_tasks and (AI.search(text) or LLM.search(text)):return p.get('citations',0)>=5
        # Advice-source experiments measure people's adoption of AI advice
        # under randomized human versus AI labels, not model-only outcomes.
        labelled_advice = (re.search(r'\b(?:advice source|AI advice|trustworthy as human experts)\b',title,re.I)
                           and observed_comparison
                           and re.search(r'\b(?:randomi[sz]ed|randomly assigned)\b',conversation_source,re.I)
                           and re.search(r'\bexperiment\b',conversation_source,re.I)
                           and re.search(r'\b(?:labelled|labeled)\b',conversation_source,re.I)
                           and re.search(r'\bhuman experts?\b',conversation_source,re.I)
                           and re.search(r'\bweight of advice\b',conversation_source,re.I))
        if labelled_advice and AI.search(text):return p.get('citations',0)>=5
        # Spoken-conversation comparisons study human interaction behavior using
        # recorded speech and independent human judgments of the transcripts.
        spoken_dialogue = (re.search(r'\bspoken human conversations?\b',title,re.I)
                           and observed_comparison
                           and re.search(r'\b(?:human telephone conversations?|recorded human conversations?)\b',conversation_source,re.I)
                           and re.search(r'\btranscripts?\b',conversation_source,re.I)
                           and re.search(r'\b(?:human judges|human raters|human participants)\b',conversation_source,re.I)
                           and re.search(r'\b(?:syntactic|lexical|conceptual) alignment\b',conversation_source,re.I)
                           and re.search(r'\b(?:distinguish\w*|identif\w*)\b',conversation_source,re.I))
        if spoken_dialogue and LLM.search(text):return p.get('citations',0)>=5
        # Controlled advice-taking studies measure human trust and behavioral
        # reliance while keeping the recommended decisions comparable.
        explanation_reliance = (re.search(r'\bAI explanations? on trust and reliance\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\b(?:between.subjects?|randomi[sz]ed)\b',conversation_source,re.I)
                               and re.search(r'\bexperiment\b',conversation_source,re.I)
                               and re.search(r'\b(?:identical|constant|same) recommendations?\b',conversation_source,re.I)
                               and re.search(r'\b(?:behavioral|behavioural) reliance\b',conversation_source,re.I)
                               and re.search(r'\battitudinal trust\b',conversation_source,re.I))
        if explanation_reliance and AI.search(title):return p.get('citations',0)>=5
        # Peer evaluations of AI-assisted clinicians are measured social
        # judgments when the study actually varies AI use in human vignettes.
        clinician_perceptions = (re.search(r'\bpeer perceptions of clinicians\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\bpracticing clinicians\b',conversation_source,re.I)
                                and re.search(r'\brandomi[sz]ed experiment\b',conversation_source,re.I)
                                and re.search(r'\bvignettes?\b',conversation_source,re.I)
                                and re.search(r'\bclinical skills?\b',conversation_source,re.I)
                                and re.search(r'\bratings?\b',conversation_source,re.I))
        if clinician_perceptions and AI.search(title):return p.get('citations',0)>=5
        # Human creative ideation experiments examine students' generated
        # designs and measured creativity under actual AI use conditions.
        creative_ideation = (re.search(r'\bcreative ideation\b',title,re.I)
                             and observed_comparison
                             and re.search(r'\bengineering students\b',conversation_source,re.I)
                             and re.search(r'\brandomi[sz]ed controlled experiment\b',conversation_source,re.I)
                             and re.search(r'\bpeer.assess\w*\b',conversation_source,re.I)
                             and re.search(r'\bcreativity\b',conversation_source,re.I)
                             and re.search(r'\bideas\b',conversation_source,re.I))
        if creative_ideation and LLM.search(text):return p.get('citations',0)>=5
        # Controlled conversational comparisons measure people's social
        # connection to a chatbot through reported interpersonal closeness.
        chatbot_connection = (re.search(r'\bsocial connection with AI chatbots\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bhuman participants\b',conversation_source,re.I)
                              and re.search(r'\bexperiments?\b',conversation_source,re.I)
                              and re.search(r'\bresponse style\b',conversation_source,re.I)
                              and re.search(r'\binterpersonal closeness\b',conversation_source,re.I)
                              and re.search(r'\bself.disclosure\b',conversation_source,re.I)
                              and re.search(r'\bcompar\w*\b',conversation_source,re.I))
        if chatbot_connection and AI.search(text):return p.get('citations',0)>=5
        # A randomized warning intervention can measure human advice-taking
        # even when the title does not identify the participants as people.
        advice_warning_trial = (re.search(r'\bwarnings?\b',title,re.I)
                                and re.search(r'\brandomi[sz]ed controlled trial\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\bmedical students\b',conversation_source,re.I)
                                and re.search(r'\b(?:randomi[sz]ed|randomly assigned)\b',conversation_source,re.I)
                                and re.search(r'\badvice.taking\b',conversation_source,re.I)
                                and re.search(r'\bdiagnostic (?:choices?|decisions?|behaviou?r)\b',conversation_source,re.I))
        if advice_warning_trial and LLM.search(title):return p.get('citations',0)>=5
        # Joint demographic stereotypes qualify through observed human choices,
        # learned image analysis and an empirical census benchmark.
        demographic_distortion = (re.search(r'\bage and gender distortion\b',title,re.I)
                                   and observed_comparison
                                   and re.search(r'\bhuman participants\b',conversation_source,re.I)
                                   and re.search(r'\bpre.registered experiment\b',text,re.I)
                                   and re.search(r'\bcensus\b',text,re.I)
                                   and re.search(r'\bhiring preferences\b',text,re.I)
                                   and re.search(r'\bmachine learning\b',text,re.I))
        if demographic_distortion:return p.get('citations',0)>=5
        # Dynamic visual categorization studies cognition using learned neural
        # decoders. Require real participants, measured fMRI and held-out tests.
        visual_categorization = (re.search(r'\bcategori[sz]ation\b',title,re.I)
                                 and re.search(r'\bhuman visual cortex\b',title,re.I)
                                 and observed_comparison
                                 and re.search(r'\bhuman participants\b',conversation_source,re.I)
                                 and AI.search(text)
                                 and re.search(r'\bfMRI\b',text,re.I)
                                 and re.search(r'\bclassifiers?\b',text,re.I)
                                 and re.search(r'\bcross.validat\w*\b',text,re.I))
        if visual_categorization:return p.get('citations',0)>=5
        # Population mobility is human behaviour measured in census/statistical
        # records. Require an AI model and held-out validation, not a simulation.
        human_migration = (re.search(r'\bhuman migration\b',title,re.I)
                           and AI.search(text)
                           and observed_migration_data(text)
                           and re.search(r'\bheld.out (?:data|observations|records)\b',text,re.I))
        if human_migration:return p.get('citations',0)>=5
        if human_event_segmentation:return p.get('citations',0)>=5
        if constituent_prediction:return p.get('citations',0)>=5
        # Social-support writing studies measure human communication and
        # judgements when real people create and evaluate the messages.
        social_support = (re.search(r'\bAI.mediated social support\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bsupport messages\b',text,re.I)
                          and re.search(r'\bhelpfulness\b',text,re.I)
                          and re.search(r'\bauthenticity\b',text,re.I)
                          and re.search(r'\b(?:rat\w*|evaluat\w*)\b',text,re.I))
        if social_support and LLM.search(text):return p.get('citations',0)>=5
        # Compare creative design diversity with real human-generated ideas,
        # rather than treating model-only design generation as human research.
        design_diversity = (re.search(r'\bdiverse design concepts\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bhuman.crowdsourced solutions\b',text,re.I)
                            and re.search(r'\bdiversity metrics\b',text,re.I)
                            and re.search(r'\bcompar\w*\b',text,re.I))
        if design_diversity and LLM.search(text):return p.get('citations',0)>=5
        # Speech BCIs study human language through measured neural recordings.
        # Require actual participants and an AI decoder, not simulated signals
        # or a language model merely attached as an output application.
        human_speech_decoder = (re.search(r'\b(?:brain.computer interfaces?|brain.to.sentence decod\w*)\b',title,re.I)
                                and re.search(r'\bdecod\w*\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\bhuman (?:participants?|subjects?)\b',conversation_source,re.I)
                                and re.search(r'\b(?:ECoG|s?EEG|electrocorticograph\w*|stereoelectroencephalograph\w*)\b',text,re.I)
                                and re.search(r'\b(?:speech|syllables?)\b',text,re.I)
                                and re.search(r'\b(?:neural networks?|LSTM|transformers?)\b',text,re.I)
                                and not re.search(r'\b(?:synthetic|simulated) (?:ECoG|s?EEG|stereoelectroencephalograph\w*|neural signals?|brain recordings?)\b',text,re.I))
        if human_speech_decoder:return p.get('citations',0)>=5
        # Writing-assistant studies can measure human attitude change without
        # naming humans in the title. Retain real-data and influence gates.
        writing_attitudes = (re.search(r'\bwriting assistants?\b',title,re.I)
                             and re.search(r'\battitudes\b',title,re.I)
                             and observed_comparison
                             and re.search(r'\bpreregistered\b',text,re.I)
                             and re.search(r'\brandom(?:ized|ised|ly assigned)\b',text,re.I)
                             and re.search(r'\bposttask (?:survey|attitudes)\b',text,re.I))
        if writing_attitudes and LLM.search(text):return p.get('citations',0)>=5
        # Attributing mental states to AI is human social cognition. Require
        # an observed decision task, not a benchmark of model consciousness.
        human_trust = (re.search(r'\bmental state attributions?\b',title,re.I)
                       and re.search(r'\btrust\b',title,re.I)
                       and observed_comparison
                       and re.search(r'\bpreregistered experiment\b',text,re.I)
                       and re.search(r'\badvice[ -](?:acceptance|taking)\b',text,re.I)
                       and re.search(r'\bdecision.making task\b',text,re.I))
        if human_trust and LLM.search(text):return p.get('citations',0)>=5
        # Connectome prediction can study human cognitive ability even when
        # the title says intelligence rather than cognition. Require measured
        # human data, cognitive tests and validated machine-learning prediction.
        human_intelligence = (re.search(r'\bgeneral intelligence\b',title,re.I)
                              and re.search(r'\bhuman connectome\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bcognitive tests?\b',text,re.I)
                              and re.search(r'\bcross.validation\b',text,re.I)
                              and re.search(r'\bpredict\w*\b',text,re.I)
                              and not re.search(r'\b(?:synthetic|simulated) (?:human |brain )?(?:data|fMRI|connectomes?)\b',text,re.I))
        if human_intelligence and AI.search(text):return p.get('citations',0)>=5
        # Cortex-aligned models study visual representation when predictions
        # are tested against real human recordings, not model similarity alone.
        cortical_vision = (re.search(r'\bcortex.aligned\b',title,re.I)
                           and observed_comparison
                           and re.search(r'\bhuman (?:fMRI|neural) (?:data|responses)\b',text,re.I)
                           and re.search(r'\bvisual cort(?:ex|ices)\b',text,re.I)
                           and re.search(r'\bpredict\w*\b',text,re.I)
                           and not re.search(r'\b(?:synthetic|simulated) human (?:fMRI|neural)\b',text,re.I))
        if cortical_vision and AI.search(text):return p.get('citations',0)>=5
        # Empirical scales can measure dependency on LLMs or reliance on generative AI.
        genai_reliance = re.search(r'\breliance on generative AI\b',title,re.I)
        dependency = re.search(r'\b(?:dependency|dependencies)\b',title,re.I)
        reliance_scale = ((genai_reliance or dependency)
                          and re.search(r'\bscale\b',title,re.I)
                          and observed_comparison
                          and re.search(r'\bquestionnaire\b',text,re.I)
                          and re.search(r'\bfactor analyses\b',text,re.I)
                          and re.search(r'\b(?:validat\w*|validity)\b',text,re.I))
        if reliance_scale and (genai_reliance or LLM.search(text)):
            return p.get('citations',0)>=5
        # Training-distribution experiments compare human memory and rule
        # generalization with transformers, rather than model-only learning.
        human_rule_learning = (re.search(r'\blearning in humans\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\brule learning\b',text,re.I)
                               and re.search(r'\btraining distribution\b',text,re.I)
                               and re.search(r'\bin.context\b',text,re.I)
                               and re.search(r'\bin.weights\b',text,re.I))
        if human_rule_learning and AI.search(text):return p.get('citations',0)>=5
        # Reservoir models built from measured human connectomes study memory;
        # a synthetic neural-network capacity benchmark alone does not qualify.
        human_memory_capacity = (re.search(r'\bcomputational memory capacity\b',title,re.I)
                                 and observed_comparison
                                 and re.search(r'\breservoir computing\b',text,re.I)
                                 and re.search(r'\bbrain anatomical connectivity\b',text,re.I))
        if human_memory_capacity and AI.search(text):return p.get('citations',0)>=5
        # People's estimates of AI knowledge are metacognitive judgments.
        # Keep observed human experiments and the influence threshold; model
        # confidence calibration by itself is not research on human cognition.
        human_confidence = (re.search(r'\b(?:people think they know|human confidence|user confidence)\b',title,re.I)
                            and observed_comparison
                            and re.search(r'\bexperiments?\b',text,re.I)
                            and re.search(r'\bhuman confidence\b',text,re.I)
                            and re.search(r'\bcalibration\b',text,re.I)
                            and re.search(r'\bdiscrimination\b',text,re.I))
        if human_confidence and LLM.search(text):return p.get('citations',0)>=5
        # Metacognition studies may name self-assessment rather than humans in
        # their title. Require observed people, task performance and a no-AI
        # comparison; model self-evaluation alone does not qualify.
        human_metacognition = (re.search(r'\bmetacogni(?:tion|tive)\b',title,re.I)
                               and observed_comparison
                               and re.search(r'\bself.assessment\b',text,re.I)
                               and re.search(r'\btask performance\b',text,re.I)
                               and re.search(r'\b(?:without AI|no.AI)\b',text,re.I))
        if human_metacognition and (LLM.search(text) or AI.search(text)):
            return p.get('citations',0)>=5
        # Human verification of AI suggestions measures cognitive bias too.
        # Require a randomized human experiment and measured error correction,
        # rather than a model-only evaluation or a conceptual workflow proposal.
        human_verification = (re.search(r'\bhumans evaluate AI.generated suggestions\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\brandomi[sz]ed experiment\b',text,re.I)
                              and re.search(r'\bcognitive bias\b',text,re.I)
                              and re.search(r'\berror correction\b',text,re.I)
                              and re.search(r'\baccuracy\b',text,re.I))
        if human_verification and AI.search(text):return p.get('citations',0)>=5
        # Evaluation methods qualify when tested in a trial of observed decisions.
        decision_trial = (
            re.search(r'\bAI help(?:s)? humans make better decisions\b', title, re.I)
            and observed_comparison
            and re.search(r'\brandomi[sz]ed controlled trial\b', text, re.I)
            and re.search(r'\b(?:algorithmic|AI.generated) recommendations?\b', text, re.I)
            and re.search(r'\b(?:misclassification|classification (?:performance|accuracy))\b', text, re.I)
        )
        if decision_trial:return p.get('citations',0)>=5
        # Rewriting studies can test human trait inference from language even
        # when the title says linguistic diversity rather than human cognition.
        # Require observed people and paired author-attribute predictions.
        human_writing = (re.search(r'\blinguistic diversity\b',title,re.I)
                         and observed_comparison
                         and re.search(r'\bhuman.authored texts\b',text,re.I)
                         and re.search(r'\bpersonality\b',text,re.I)
                         and re.search(r'\bauthor.attribute predictions\b',text,re.I)
                         and re.search(r'\bpaired\b',text,re.I))
        if human_writing and LLM.search(text):return p.get('citations',0)>=5
        # Biological neural networks refer to brain tissue, not an AI method.
        text = re.sub(r'\bbiological neural networks?\b', '', text, flags=re.I)
        # Reinforcement-learning models can explain people's generalization.
        # Keep the human-experiment and influence requirements for this route.
        human_generalization = (re.search(r'\bhumans? learn generalizable representations\b',title,re.I)
                                and observed_comparison
                                and re.search(r'\breinforcement learning\b',text,re.I)
                                and re.search(r'\bexperiments\b',text,re.I)
                                and re.search(r'\bcompar\w*\b',text,re.I))
        if human_generalization and AI.search(text):return p.get('citations',0)>=5
        # Cognitive-strategy studies may name the method rather than the species
        # in their title. Require observed human data in the abstract or verified
        # source notes; animal-only and simulated-agent studies do not qualify.
        human_strategy = (re.search(r'\bcognitive (?:strategies|algorithms|flexibility)\b',title,re.I)
                          and OBSERVED_HUMANS.search(text) and human_research_source(text))
        # Perceptual and social judgements are human cognition too. Only add
        # this title route when the source supplies actual human observations.
        judgement_source = SIMULATED_HUMAN_REFERENCES.sub('',p.get('abstract','')[:1400])
        # Social-game experiments measure people's reactions to AI delegation.
        # Require observed human decisions and an empirical economic-game design.
        human_social_games = (re.search(r'\breactions?\b',title,re.I)
                              and re.search(r'\bsocial interactions?\b',title,re.I)
                              and OBSERVED_HUMANS.search(judgement_source)
                              and human_research_source(judgement_source)
                              and re.search(r'\bpreregistered (?:online )?experiment\b',judgement_source,re.I)
                              and re.search(r'\beconomic (?:two.player )?games\b',judgement_source,re.I)
                              and re.search(r'\btrust\b',judgement_source,re.I)
                              and re.search(r'\bcooperation\b',judgement_source,re.I))
        if human_social_games and (LLM.search(text) or AI.search(text)):
            return p.get('citations',0) >= 5
        # Divergent-thinking comparisons study human creative cognition. Require
        # observed human task data and semantic scoring, not model-only output.
        human_creativity = (re.search(r'\bdivergent creativity\b',title,re.I)
                            and OBSERVED_HUMANS.search(judgement_source)
                            and human_research_source(judgement_source)
                            and re.search(r'\bdivergent association task\b',judgement_source,re.I)
                            and re.search(r'\bsemantic divergence\b',judgement_source,re.I)
                            and re.search(r'\bcompar\w*\b',judgement_source,re.I))
        if human_creativity and (LLM.search(text) or AI.search(text)):
            return p.get('citations',0) >= 5
        # Population-level creative diversity is also human cognition. Keep
        # observed participants and explicit human/model task comparisons.
        creative_diversity = (re.search(r'\bhomogeneously creative\b',title,re.I)
                              and observed_comparison
                              and re.search(r'\bcreativity tasks\b',text,re.I)
                              and re.search(r'\bsemantic similarity\b',text,re.I)
                              and re.search(r'\bcompar\w*\b',text,re.I))
        if creative_diversity and LLM.search(text):return p.get('citations',0)>=5
        # Teamwork experiments study people's performance and social responses
        # to AI. Require observed people, random assignment and both outcomes.
        human_teamwork = (re.search(r'\bteamwork\b',title,re.I)
                          and OBSERVED_HUMANS.search(judgement_source)
                          and human_research_source(judgement_source)
                          and re.search(r'\bfield experiment\b',judgement_source,re.I)
                          and re.search(r'\b(?:randomi[sz]ed|randomly assigned)\b',judgement_source,re.I)
                          and re.search(r'\bperformance\b',judgement_source,re.I)
                          and re.search(r'\bself.reported emotional responses\b',judgement_source,re.I))
        if human_teamwork and (LLM.search(text) or AI.search(text)):
            return p.get('citations',0) >= 5
        # Authorship attribution and aesthetic ratings measure people's responses
        # to AI poetry. A model-only writing benchmark does not meet this route.
        poetry_judgements = (re.search(r'\bpoetry\b',title,re.I)
                             and OBSERVED_HUMANS.search(judgement_source)
                             and human_research_source(judgement_source)
                             and re.search(r'\b(?:randomi[sz]ed|randomly assigned)\b',judgement_source,re.I)
                             and re.search(r'\b(?:authorship|human.authored)\b',judgement_source,re.I)
                             and re.search(r'\b(?:aesthetic|qualitative) ratings\b',judgement_source,re.I))
        if poetry_judgements and (LLM.search(text) or AI.search(text)):
            return p.get('citations',0) >= 5
        # Perceived feedback quality is a human judgement, not model accuracy.
        # Require the same students' ratings with and without provider identity.
        feedback_judgements = (re.search(r'\bstudent biases\b',title,re.I)
                               and re.search(r'\bfeedback\b',title,re.I)
                               and OBSERVED_HUMANS.search(judgement_source)
                               and human_research_source(judgement_source)
                               and re.search(r'\bwithin.subject\b',judgement_source,re.I)
                               and re.search(r'\bblind condition\b',judgement_source,re.I)
                               and re.search(r'\binformed condition\b',judgement_source,re.I)
                               and re.search(r'\b(?:ratings|evaluat\w*)\b',judgement_source,re.I))
        if feedback_judgements and (LLM.search(text) or AI.search(text)):
            return p.get('citations',0) >= 5
        judgement_sample = (OBSERVED_HUMANS.search(judgement_source)
                            or re.search(r'\b(?:participants?|subjects?|respondents?|volunteers?)\b',judgement_source,re.I))
        human_judgement = HUMAN_JUDGEMENT.search(title) and judgement_sample and human_research_source(judgement_source)
        # Human relationship responses to AI are measurable social behaviour.
        # Require observed people, not a discussion of future or simulated bonds.
        human_closeness = (re.search(r'\binterpersonal closeness\b',title,re.I)
                           and OBSERVED_HUMANS.search(judgement_source)
                           and human_research_source(judgement_source))
        # Loneliness experiments measure human responses to AI companionship.
        # Require real participants and reported outcomes, not chatbot feelings.
        human_loneliness = (re.search(r'\bloneliness\b',title,re.I)
                            and OBSERVED_HUMANS.search(judgement_source)
                            and human_research_source(judgement_source)
                            and re.search(r'\b(?:randomi[sz]ed|randomly assigned)\b',judgement_source,re.I)
                            and re.search(r'\b(?:self.report\w*|loneliness ratings?)\b',judgement_source,re.I))
        # Persuasion experiments study people's responses to AI. Keep this in
        # slot 2 and require observed people plus the existing influence gate.
        human_persuasion = (re.search(r'\b(?:persuad\w* (?:voters|people|humans)|conversational persuasiveness)\b',title,re.I)
                            and OBSERVED_HUMANS.search(judgement_source)
                            and human_research_source(judgement_source))
        # Human learning includes skill acquisition and knowledge formation.
        # Require an observed experiment, not AI benchmark learning curves.
        human_learning = (re.search(r'\blearning\b',title,re.I)
                          and OBSERVED_HUMANS.search(judgement_source)
                          and human_research_source(judgement_source)
                          and re.search(r'\b(?:field experiment|randomi[sz]ed|randomly assigned)\b',judgement_source,re.I)
                          and ((re.search(r'\bstudents?\b',judgement_source,re.I)
                                and re.search(r'\b(?:exams?|learning outcomes?|skill acquisition)\b',judgement_source,re.I))
                               or (re.search(r'\bdepth of learning\b',title,re.I)
                                   and re.search(r'\bknowledge\b',judgement_source,re.I))))
        # AI-generated emotional-intelligence tests can study human measurement.
        # A model-only test score is insufficient: require human validation.
        human_emotion_tests = (re.search(r'\bemotional intelligence tests?\b',title,re.I)
                              and OBSERVED_HUMANS.search(judgement_source)
                              and human_research_source(judgement_source)
                              and re.search(r'\b(?:psychometric|validation|validity)\b',judgement_source,re.I))
        # Decision-support experiments study how people actually use AI advice.
        # Model-only medical benchmarks and simulated users are insufficient.
        human_decision_support = (re.search(r'\b(?:decision support|medical assistants? for (?:the )?general public|clinical decision.making of medical students)\b',title,re.I)
                                  and OBSERVED_HUMANS.search(judgement_source)
                                  and human_research_source(judgement_source)
                                  and re.search(r'\b(?:randomi[sz]ed|randomly assigned)\b',judgement_source,re.I)
                                  and re.search(r'\b(?:human decisions?|choos\w* a course of action)\b',judgement_source,re.I))
        # Representation comparisons can study human cognition without naming
        # cognition in the title. Require observed humans and cognitive content.
        human_alignment = (re.search(r'\brepresentational alignment\b',title,re.I)
                           and OBSERVED_HUMANS.search(text) and human_research_source(text)
                           and re.search(r'\b(?:visual|semantic|cognitive) (?:representations?|dimensions?)\b',text,re.I))
        # Visual processing studies also model human cognition. Require actual
        # human measurements, not a claim about human-like computer vision.
        visual_source = SIMULATED_HUMAN_REFERENCES.sub('',p.get('abstract','')[:1400])
        human_visual_processing = (re.search(r'\bhuman (?:visual (?:motion )?processing|developmental visual (?:diet|experience))\b',title,re.I)
                                   and OBSERVED_HUMANS.search(visual_source)
                                   and human_research_source(visual_source))
        return bool((COGNITION.search(title) or LANGUAGE_COGNITION.search(title) or human_judgement or human_closeness or human_persuasion or human_alignment or human_visual_processing or human_conversation or human_concepts or human_affect or human_imitation or human_language_prediction or empathic_judgement or human_emotion_tests or human_learning or human_decision_support or human_loneliness) and (HUMAN_SUBJECT_TITLE.search(title) or human_strategy or empathic_judgement or human_emotion_tests or human_persuasion or human_learning or human_decision_support or human_loneliness) and (PERSON_TARGET.search(text) or LANGUAGE_COGNITION.search(title) or human_judgement or human_closeness or human_persuasion or human_visual_processing or human_conversation or human_concepts or human_affect or human_imitation or human_language_prediction or empathic_judgement or human_emotion_tests or human_learning or human_decision_support or human_loneliness) and (LLM.search(text) or AI.search(text))) and p.get('citations',0) >= 5 and not re.search(r'framework for|theoretical framework', title, re.I) and (bool(human_concepts) or not re.search(r'conceptual', title, re.I))
    return p.get('citations',0) > 0 and bool(ESTABLISHED_PUBLISHERS.search(p.get('publisher','')))

def score(p, slot, today):
    age = max((today-dt.date.fromisoformat(p['published'])).days,1)
    cites = p.get('citations',0)
    rate = cites / max(age/30,1)
    if slot == 3:
        return math.log1p(rate)*3 + math.log1p(cites) + 0.5*math.exp(-age/180)
    relevance = min(len(set(m.group().lower() for m in HUMAN.finditer(p['title']))),4)
    return relevance + 3*math.exp(-age/180) + 3*math.log1p(cites)

def select_papers(pool, seen, today):
    selected, used = [], set()
    for slot in (1,2,3):
        max_days = 365 if slot == 3 else 730
        candidates = [p for p in pool if not item_keys(p,'papers').intersection(used | seen) and relevant(p,slot) and 0 <= (today-dt.date.fromisoformat(p['published'])).days <= max_days]
        if not candidates:
            raise RuntimeError(f'No unpublished qualifying paper for slot {slot}; keep previous edition without repeating content')
        if slot == 1:
            preferred = [p for p in candidates if is_nsc(p)]
            candidates = preferred or candidates
        recent = [p for p in candidates if (today-dt.date.fromisoformat(p['published'])).days <= 180]
        if slot == 1:
            candidates = recent or candidates
        chosen = copy.deepcopy(max(candidates, key=lambda p:(score(p,slot,today),p['published'],p['doi'])))
        chosen.pop('_excluded_slots',None)
        chosen['slot'] = slot
        age = (today-dt.date.fromisoformat(chosen['published'])).days
        chosen['freshness'] = '近期研究' if age <= 180 else '延伸阅读 · 较早发表'
        if slot == 1 and not is_nsc(chosen):
            chosen['freshness'] += ' · 其他期刊补充'
        cite = chosen.get('citations',0)
        rate = round(cite/max(age/30,1),2)
        chosen['reason'] = {
            1:'题录涉及语言模型与人的认知、行为或神经表征，适合追踪 LLM 对人的理解与建模。',
            2:'使用人工智能研究人的认知、行为或脑机制，综合主题匹配、引用数与发表时间入选。',
            3:f'本次跨领域候选中热度评分最高的未读研究：公开记录 {cite} 次引用，约 {rate} 次 / 月。'
        }[slot]
        chosen['evidence'] = f'检索时间：{today}；来源：Crossref；引用数 {cite}，距发表 {age} 天。'+ ('优先匹配期刊品牌与主题，再考虑新近程度和引用。' if slot == 1 else '评分依据公开题录、引用总数与发表时间。') + '引用统计可能滞后且存在学科偏差。题录规则筛选未替代人工阅读全文，请以原文为准。'
        if chosen.get('publication_date_source'):
            chosen['evidence'] += '发表日期已按经来源核实的首次在线日期校正。'
        abstract = chosen.pop('abstract','')
        chosen['_source_text'] = abstract
        if chosen.get('abstract_source'):
            chosen['_summary_source']=chosen.pop('abstract_source')
        chosen['summary'] = ''
        chosen['tag'] = ['认知与行为建模','研究人的人工智能工作','跨学科 / 引用热度'][slot-1]
        chosen['ranking_score'] = round(score(chosen,slot,today),4)
        selected.append(chosen)
        used.update(item_keys(chosen,'papers'))
    return selected

def parse_date(value):
    value = value.strip()
    try: return dt.datetime.fromisoformat(value.replace('Z','+00:00')).date()
    except ValueError: pass
    try: return parsedate_to_datetime(value).date()
    except (ValueError, TypeError): pass
    m = re.search(r'(20\d{2})[-/](\d{2})[-/](\d{2})',value)
    if m:
        try: return dt.date(*map(int,m.groups()))
        except ValueError: pass
    m = re.search(r'(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),?\s+(20\d{2})', value,re.I)
    if m:
        month = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'].index(m[1][:3].lower())+1
        try: return dt.date(int(m[3]),month,int(m[2]))
        except ValueError: pass
    return None

def news_kind(text):
    if re.search(r'technical report|system card|model card|技术报告',text,re.I): return '技术报告'
    if re.search(r'report|safety|misuse|security|安全',text,re.I): return '安全 / 报告'
    if re.search(r'introducing|release|launch|发布|^v\d',text,re.I): return '产品发布'
    return '研究 / 公司动态'

def parse_feed(content, config, today):
    root = ET.fromstring(content)
    items = root.findall('.//item') or root.findall('{http://www.w3.org/2005/Atom}entry')
    result = []
    excluded = {canonical_url(url) for url in config.get('exclude_urls', ())}
    def local(tag): return tag.rsplit('}',1)[-1]
    for item in items:
        fields = {local(x.tag):x for x in item}
        def txt(*keys):
            for k in keys:
                if k in fields: return ''.join(fields[k].itertext()).strip()
            return ''
        url = txt('link')
        if not url:
            for x in item:
                if local(x.tag)=='link' and x.get('rel','alternate')=='alternate':
                    url=x.get('href','');break
        if not url.startswith('https://') or canonical_url(url) in excluded:
            continue
        published = parse_date(txt('pubDate','published','date','updated'))
        title = clean(txt('title'))
        # Weekly game catalogues are not AI research or company AI progress.
        if config['company'] == 'NVIDIA' and '/geforce-now-thursday-' in url:
            continue
        if config['company'] == 'Qwen':
            if not re.fullmatch(r'(?:Release\s+)?v\d+\.\d+\.\d+',title):continue
            title = 'Qwen Code · '+title
        source_text = clean(txt('encoded','content','description','summary'))
        if not published or not title: continue
        if not 0 <= (today-published).days <= 21: continue
        result.append({'company':config['company'],'kind':news_kind(title), 'published':str(published), 'title':title,'summary':'','_source_text':source_text,'url':url, 'source_feed':config['url']})
    return result

class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.current=None;self.skip=0;self.metas={};self.h1='';self.in_h1=False
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag in ('script','style'):self.skip+=1
        if tag=='a': self.current={'href':a.get('href',''),'text':'','date':''}
        if tag=='time' and self.current is not None:self.current['date']=a.get('datetime','')
        if tag=='h1':self.in_h1=True
        if tag=='meta':self.metas[a.get('property',a.get('name',''))]=a.get('content','')
    def handle_endtag(self,tag):
        if tag in ('script','style'):self.skip=max(0,self.skip-1)
        if tag=='a' and self.current is not None:self.links.append(self.current);self.current=None
        if tag=='h1':self.in_h1=False
        if self.current is not None:self.current['text']+=' '
    def handle_data(self,data):
        if self.skip:return
        if self.current is not None:self.current['text']+=data+' '
        if self.in_h1:self.h1+=data+' '

def parse_page(content, config, today):
    parser = LinkParser();parser.feed(content)
    result=[];used=set()
    for link in parser.links:
        url = urllib.parse.urljoin(config['url'],link['href'])
        parsed = urllib.parse.urlsplit(url)
        if parsed.hostname != urllib.parse.urlsplit(config['url']).hostname:continue
        if url in used or not any(parsed.path.startswith(p) for p in config['path_prefixes']):continue
        text = clean(link['text'])
        published = parse_date(link['date']) or parse_date(text)
        # DeepSeek docs encode YYMMDD in canonical article URLs; fetch metadata
        # to confirm dates when the link itself doesn't contain a full date.
        if not published and config['company']=='DeepSeek' and re.search(r'/news/news\d{6}/?$',parsed.path):
            if len(used)>=8:continue
            child=LinkParser();child.feed(fetch(url))
            published=parse_date(child.metas.get('article:published_time','')) or parse_date(child.h1)
            if not published:
                raw=re.search(r'news(\d{6})',parsed.path)[1]
                try: published=dt.date(2000+int(raw[:2]),int(raw[2:4]),int(raw[4:]))
                except ValueError:continue
        if not published or not 0 <= (today-published).days <= 21:continue
        title = re.sub(r'\b(?:Announcements|Products?|News|Research)\b','',text,flags=re.I)
        title = re.sub(r'\b[A-Z][a-z]{2,8}\s+\d{1,2},?\s+20\d{2}\b','',title)
        title = re.sub(r'20\d{2}[-/]\d{2}[-/]\d{2}','',title).strip(' ·|-')
        if not title:continue
        # Fetch the known company article for an exact headline when the listing
        # combines the headline and description in one anchor.
        if len(title.split())>18:
            child=LinkParser();child.feed(fetch(url))
            title=clean(child.h1 or child.metas.get('og:title','') or title)
        title=excerpt(title,24)
        result.append({'company':config['company'],'kind':news_kind(title),'published':str(published),'title':title,'summary':'','url':url,'source_page':config['url']})
        used.add(url)
    return result

def choose_news(news, seen):
    ordered=[]
    used=set(seen)
    for item in sorted(news,key=lambda x:x['published'],reverse=True):
        keys=item_keys(item,'news')
        if keys.intersection(used):continue
        ordered.append(item)
        used.update(keys)
    out=[];counts={}
    # Prefer diversity; reserve a slot for a domestic source when one is available.
    domestic=next((x for x in ordered if x['company'] in {'Qwen','DeepSeek','MiniMax'}),None)
    if domestic:out.append(domestic);counts[domestic['company']]=1
    for limit in (1,2):
        for n in ordered:
            if n in out or counts.get(n['company'],0)>=limit:continue
            out.append(n);counts[n['company']]=counts.get(n['company'],0)+1
            if len(out)>=6:break
        if len(out)>=6:break
    return sorted(out,key=lambda x:x['published'],reverse=True)

def generate(today):
    configs=json.loads((ROOT/'data/sources.json').read_text())
    history=load_history(DATA)
    seen=history_keys(history,'papers')
    jobs={
      'Indexed LLM human research':lambda:europe_pmc_candidates('(TITLE_ABS:"large language model" OR TITLE_ABS:"language models") AND (TITLE_ABS:brain OR TITLE_ABS:"human behaviour" OR TITLE_ABS:"human cognition" OR TITLE_ABS:"theory of mind" OR TITLE_ABS:personality OR TITLE_ABS:"social science experiments" OR TITLE_ABS:"human empathy")',today,seen),
      'Indexed AI human research':lambda:europe_pmc_candidates('(TITLE_ABS:"machine learning" OR TITLE_ABS:"artificial intelligence" OR TITLE_ABS:"deep learning" OR TITLE_ABS:"neural networks" OR TITLE_ABS:"neural network") AND (TITLE_ABS:"human decisions" OR TITLE_ABS:"human cognition" OR TITLE_ABS:"human behaviour" OR TITLE_ABS:"human brain" OR TITLE_ABS:"human reward" OR TITLE_ABS:"human hippocampus")',today,seen),
      'Human decision models':lambda:crossref('human decisions machine learning',today,rows=180),
      'AI cognitive strategies':lambda:crossref('cognitive strategies recurrent neural networks',today),
      'AI human judgement':lambda:crossref('human AI feedback perceptual emotional social judgements',today),
      'AI personality correlations':lambda:crossref('AI humans predicting correlations personality items',today),
      'LLM human modelling':lambda:crossref('large language models human behavior prediction',today),
      'Human reasoning models':lambda:crossref('large reasoning models humans',today,rows=180),
      'LLM human memory':lambda:crossref('language models human memory',today,rows=180),
      'LLM human concepts':lambda:crossref('language models human concepts',today,rows=180),
      'Human visual representations':lambda:crossref('human visual representations',today,rows=180),
      'Human concept formation':lambda:crossref('neural network human concept formation',today,rows=180),
      'Human sentence representations':lambda:crossref('language models human sentence representation',today,rows=180),
      'LLM social norms':lambda:crossref('large language models human social norms',today),
      'LLM belief modelling':lambda:crossref('large language models human beliefs',today,rows=180),
      'LLM social experiments':lambda:crossref('large language models social science experiments',today),
      'AI human empathy':lambda:crossref('human empathy artificial intelligence',today),
      'LLM cognition':lambda:crossref('language models human cognition brain theory of mind',today),
      'AI human behaviour':lambda:crossref('artificial intelligence human cognition psychology behavior',today,days=365),
      'Human interaction':lambda:crossref('human artificial intelligence interaction experiment',today,days=365),
      'AI human cognition impact':lambda:crossref('language models human cognition behavior psychology',today,days=730,rows=180,sort='is-referenced-by-count'),
      'LLM brain alignment':lambda:crossref('language models human brain alignment',today,rows=180),
      'AI human decisions':lambda:crossref('machine learning human decision making behavior',today,rows=180),
      'AI personality prediction':lambda:crossref('artificial intelligence personality psychology prediction',today,rows=180),
      'LLM personality inference':lambda:crossref('large language models text personality inference',today),
      'LLM social reaction prediction':lambda:crossref('large language models predict human social media reactions',today),
      'Human representational alignment':lambda:crossref('representational alignment deep neural networks humans',today),
      'Neural models of cognition':lambda:crossref('deep learning human brain cognition',today,rows=180),
      'Cross-discipline annual citations':lambda:crossref('',today,days=365,rows=200,sort='is-referenced-by-count'),
      'Cross-discipline recent citations':lambda:crossref('',today,days=90,rows=150,sort='is-referenced-by-count'),
    }
    for c in configs['feeds']:
        jobs['News '+c['company']]=lambda c=c:parse_feed(fetch(c['url']),c,today)
    for c in configs['pages']:
        jobs['Page '+c['url']]=lambda c=c:parse_page(fetch(c['url']),c,today)
    papers=[];news=[];statuses=[];paper_success=0;news_success=0
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures={executor.submit(fn):name for name,fn in jobs.items()}
        for fut in as_completed(futures):
            name=futures[fut]
            try:
                rows=fut.result()
                if name.startswith(('News ','Page ')):news.extend(rows);news_success+=1
                else:papers.extend(rows);paper_success+=1
                statuses.append({'source':name,'ok':True,'items':len(rows)})
                print(f'{name}: {len(rows)} items',flush=True)
            except Exception as e:
                statuses.append({'source':name,'ok':False,'error':str(e)[:240]})
                print(f'WARNING {name}: {e}',flush=True)
    if paper_success<2 or news_success<1:
        raise RuntimeError('Insufficient live sources; preserving previous publication')
    # Append last so reviewed method evidence survives an incomplete abstract.
    reviewed=verified_fulltext_candidates(today,seen)
    papers.extend(reviewed)
    statuses.append({'source':'Verified full-text methods','ok':True,'items':len(reviewed)})
    print(f'Verified full-text methods: {len(reviewed)} items',flush=True)
    pool=apply_publication_date_corrections(apply_editorial_exclusions(merge_paper_sources(papers)),today)
    # A Chinese summary needs substantive source text. Try the next eligible
    # unseen candidate if a publisher supplies only a title or blocks access.
    excluded_papers=history_keys(history,'papers')
    prepared={}
    # Unseen pools can contain many high-ranked commentaries or inaccessible
    # abstracts. Keep searching without relaxing any content requirement.
    for _ in range(40):
        selected=select_papers(pool,excluded_papers,today)
        unavailable=[]
        retry_selection=False
        for item in selected:
            try:
                if item['doi'] not in prepared:
                    prepared[item['doi']]=source_text(item,'papers',fetch)
                text,url=prepared[item['doi']]
                if item['slot']==1 and LLM_REPORTING_ONLY.search(text):
                    # Exclude this role only; another AI method may still be a
                    # valid human study for slot 2 if it meets that slot's rules.
                    for candidate in pool:
                        if candidate['doi']==item['doi']:candidate['_excluded_slots']=[1]
                    retry_selection=True
                    print('Skipping reporting-only LLM use for slot 1: '+item['title'],flush=True)
                    continue
                if THEORY_ONLY.search(text):
                    unavailable.append(item)
                    print('Skipping non-empirical paper identified from abstract: '+item['title'],flush=True)
                    continue
                if item['slot'] in (1,2) and not human_research_source(text):
                    unavailable.append(item)
                    print('Skipping paper without evidence of human data: '+item['title'],flush=True)
                    continue
                item['_source_text']=text
                item['_summary_source']=url
            except ValueError:
                unavailable.append(item)
                print('Skipping paper without accessible abstract: '+item['title'],flush=True)
        if not unavailable and not retry_selection:break
        for item in unavailable:excluded_papers.update(item_keys(item,'papers'))
    else:raise RuntimeError('Insufficient accessible paper abstracts; preserving previous edition')
    selected_news=[]
    unavailable_news=0
    for item in choose_news(news,history_keys(history,'news')):
        try:
            text,url=source_text(item,'news',fetch)
            item['_source_text']=text
            item['_summary_source']=url
            selected_news.append(item)
        except ValueError:
            unavailable_news+=1
            print('Skipping news without accessible body: '+item['title'],flush=True)
    notices=[]
    if unavailable_news:notices.append(f'有 {unavailable_news} 条新动态缺少可用原文，暂未收录。')
    failed=sum(not s['ok'] for s in statuses)
    if failed:notices.append(f'本期有 {failed} 个来源暂时不可用，内容来自其余可用来源。')
    if not selected_news:notices.append('本期没有可用的新公司动态；历史内容不重复收录。')
    issue={'date':str(today),'generated_at':dt.datetime.now(TZ).isoformat(timespec='seconds'),'label':'DAILY EDITION','papers':selected,'news':selected_news,'notices':notices,'sources':statuses,'candidate_count':len(pool)}
    validate(issue)
    assert_unseen(issue,history)
    enrich(issue,fetch)
    apply_editorial_corrections(issue)
    issue['generated_at']=dt.datetime.now(TZ).isoformat(timespec='seconds')
    validate(issue)
    assert_unseen(issue,history)
    return issue

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--output',type=Path,help='Write a dry-run result for inspection')
    args=parser.parse_args()
    today=dt.datetime.now(TZ).date()
    path=DATA/f'{today}.json'
    if path.exists() and not args.dry_run:
        print(f'{today} already published; preserving immutable edition')
        build();return
    issue=generate(today)
    encoded=json.dumps(issue,ensure_ascii=False,indent=2)+'\n'
    if args.dry_run:
        if args.output:args.output.write_text(encoded)
        print(json.dumps({'date':issue['date'],'papers':[{k:p[k] for k in ('slot','title','journal','published','citations','freshness')} for p in issue['papers']], 'news':[(n['company'],n['title']) for n in issue['news']]},ensure_ascii=False,indent=2))
        return
    DATA.mkdir(parents=True,exist_ok=True)
    # Refuse overwrite even if another process creates today's edition mid-fetch.
    with path.open('x') as f:f.write(encoded)
    build()

if __name__=='__main__':main()
