
import os, argparse
from dotenv import load_dotenv
import matplotlib
matplotlib.use('Agg')

print("Importing libraries...", flush=True)

from datasets import load_dataset
import pandas as pd
import yaml, zipfile, io, re, json, time, hashlib, base64
import requests
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm.auto import tqdm
from packaging.version import Version
from urllib.parse import quote


# Part 1: Project setup and data loading
# Here we use the project folder to locate the dataset,
# GitHub token and results.

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / '.env')

parser = argparse.ArgumentParser()

parser.add_argument(
    '--pilot',
    type=int,
    help='Test on a small number of candidates only'
)

parser.add_argument(
    '--local-tables',
    action='store_true',
    help='Use local Parquet files instead of Hugging Face'
)

args = parser.parse_args()

DATA = ROOT / 'data'

OUT = ROOT / 'results' / (
    f'pilot_{args.pilot}' if args.pilot else 'rq1'
)

OUT.mkdir(parents=True, exist_ok=True)

CACHE = ROOT / 'cache'
CACHE.mkdir(exist_ok=True)

assert (DATA / 'yml_files.zip').exists(), 'Put yml_files.zip in data/'


def print_table(value):
    print(value.to_string() if hasattr(value, 'to_string') else value)


def table(name, columns):

    if args.local_tables:
        return pd.read_parquet(
            DATA / (name + '.parquet'),
            columns=columns
        )

    return load_dataset(
        'taher-ghaleb/PolyCI',
        name,
        split='train'
    ).select_columns(columns).to_pandas()


print('Loading PolyCI repository and CI tables...', flush=True)

repo = table(
    'REPO_DETAILS',
    ['repo_name', 'language', 'stargazers_count']
)

ci = table(
    'CI_SERVICES',
    ['repo_name', 'language', 'ci_services_list']
)


# Part 2: Selecting the repositories
# Here we select Python repositories with at least 100 stars
# that use GitHub Actions.
# We also check GitHub to exclude private, archived
# and forked repositories.

repo['repo_key'] = repo['repo_name'].str.lower()
ci['repo_key'] = ci['repo_name'].str.lower()

python = repo[
    repo['language'].str.lower().eq('python')
].copy()

popular = python[
    pd.to_numeric(
        python['stargazers_count'],
        errors='coerce'
    ).ge(100)
]

# Here we identify repositories that use GitHub Actions.

gha = ci[
    ci['language'].str.lower().eq('python')
    & ci['ci_services_list'].astype(str).str.contains(
        'GitHub Actions',
        case=False,
        regex=False
    )
]

candidates = popular[
    popular['repo_key'].isin(gha['repo_key'])
].drop_duplicates('repo_key').copy()

print('Python repositories:', python['repo_key'].nunique())

print(
    'Python repositories with 100+ stars:',
    popular['repo_key'].nunique()
)

print('Candidates using GitHub Actions:', len(candidates))

assert len(candidates), 'Check CI service labels before continuing.'

# Here we limit the number of repositories when running a sample/pilot

if args.pilot:

    candidates = candidates.sort_values(
        'repo_key'
    ).head(args.pilot).copy()

    print('PILOT ONLY:', len(candidates))


# Connecting to GitHub and checking the repositories
# We retry failed requests and cache results so that
# we avoid making the same API requests repeatedly.

session = requests.Session()

session.headers.update({
    'Authorization': 'Bearer ' + os.environ['GITHUB_TOKEN'],
    'Accept': 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28'
})

API = 'https://api.github.com'


def get_json(url, params=None):

    for attempt in range(6):

        try:

            response = session.get(
                url,
                params=params,
                timeout=45
            )

        except requests.RequestException:

            if attempt == 5:
                raise

            time.sleep(2 ** attempt)
            continue

        # Here we wait if we reach GitHub's API rate limit.

        if response.status_code in (403, 429) and (
            response.headers.get('X-RateLimit-Remaining') == '0'
            or response.status_code == 429
            or 'rate limit' in response.text.lower()
        ):

            wait = max(
                1,
                int(response.headers.get('Retry-After', '60'))
            )

            if response.headers.get('X-RateLimit-Remaining') == '0':

                wait = max(
                    wait,
                    int(
                        response.headers.get(
                            'X-RateLimit-Reset',
                            time.time()
                        )
                    ) - int(time.time()) + 5
                )

            print('Rate limit: waiting', wait, 'seconds')

            time.sleep(wait)
            continue

        if response.status_code >= 500:

            time.sleep(2 ** attempt)
            continue

        response.raise_for_status()

        return (
            response.json(),
            response.links.get('next', {}).get('url')
        )

    raise RuntimeError('GitHub request failed after retries')


def cached(key, fetch):

    path = CACHE / (
        hashlib.sha256(key.encode()).hexdigest() + '.json'
    )

    if path.exists():
        return json.loads(path.read_text())

    result = fetch()

    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result))
    temp.replace(path)

    return result


# Here we check that our GitHub connection is working.

get_json(API + '/rate_limit')

print('GitHub API ready')


# Checking repository eligibility

eligibility = []

for row in tqdm(
    candidates.itertuples(),
    total=len(candidates),
    desc='Checking repositories'
):

    try:

        info = cached(
            'repo:' + row.repo_key,
            lambda: get_json(
                API + '/repos/' + row.repo_name
            )[0]
        )

        status = 'eligible' if not any(
            info[k] for k in ['private', 'archived', 'fork']
        ) else 'excluded'

        reason = ', '.join(
            k for k in ['private', 'archived', 'fork']
            if info[k]
        )

    except Exception as e:

        status = 'unknown'
        reason = str(e)

    eligibility.append([
        row.repo_key,
        status,
        reason
    ])


checks = pd.DataFrame(
    eligibility,
    columns=['repo_key', 'eligibility', 'reason']
)

selected = candidates.merge(
    checks,
    on='repo_key'
)

selected = selected[
    selected['eligibility'].eq('eligible')
].copy()

# Here we save the repositories selected for our study.

selected.to_csv(
    OUT / 'selected_repositories.csv',
    index=False
)

print(checks['eligibility'].value_counts())

print('All eligible repositories:', len(selected))

assert len(selected), 'No eligible repositories.'


# Part 3: Getting the workflow files
# Here we open the Python ZIP and match its workflow files
# to our selected repositories.
# We use commit dates later because ZIP dates may not reflect
# the actual modification dates.

with zipfile.ZipFile(DATA / 'yml_files.zip') as outer:

    python_zip = outer.read('yml_files/python.zip')

archive = zipfile.ZipFile(io.BytesIO(python_zip))

names = set(selected['repo_key'])

rows = []

for member in archive.namelist():

    parts = member.split('/')

    if (
        len(parts) != 3
        or not parts[2].startswith('gha_')
        or not parts[2].endswith(('.yml', '.yaml'))
    ):
        continue

    key = parts[1].replace('@', '/', 1).lower()

    if key in names:

        rows.append([
            key,
            '.github/workflows/' + parts[2][4:],
            member
        ])


inventory = pd.DataFrame(
    rows,
    columns=[
        'repo_key',
        'workflow_path',
        'zip_member'
    ]
)

assert not inventory.empty, 'No matching YAML files.'

assert not inventory.duplicated(
    ['repo_key', 'workflow_path']
).any(), 'Duplicate archive paths need review.'

print('Archived workflows:', len(inventory))

print(
    'Repositories with archived workflows:',
    inventory['repo_key'].nunique()
)

print(
    'Eligible repositories without archived workflows:',
    len(names - set(inventory['repo_key']))
)

print_table(inventory.head())


# Finding the latest recorded version
# PolyCI stores the GitHub Actions directory in its commit
# history rather than individual workflow filenames in
# the records we inspected.
# Here we first find the latest recorded GitHub Actions
# commit for each repository.

cols = [
    'repo_name',
    'language',
    'configuration_file',
    'commit_sha',
    'committer_date'
]

if args.local_tables:

    import pyarrow.parquet as pq

    batches = (
        b.to_pandas()
        for b in pq.ParquetFile(
            DATA / 'COMMITS_PER_CI_FILES.parquet'
        ).iter_batches(
            batch_size=50000,
            columns=cols
        )
    )

else:

    ds = load_dataset(
        'taher-ghaleb/PolyCI',
        'COMMITS_PER_CI_FILES',
        split='train',
        streaming=True
    ).select_columns(cols)

    batches = (
        pd.DataFrame(b)
        for b in ds.iter(batch_size=50000)
    )


# Here we read the commit history in batches and only keep
# GitHub Actions records from our selected Python repositories.

chunks = []

for batch in tqdm(
    batches,
    desc='Reading commit history'
):

    paths = batch['configuration_file'].astype(str).str.replace(
        r'^\./',
        '',
        regex=True
    )

    mask = (
        batch['language'].str.lower().eq('python')
        & batch['repo_name'].str.lower().isin(names)
        & (
            paths.eq('.github/workflows')
            | paths.str.startswith('.github/workflows/')
        )
    )

    if mask.any():
        chunks.append(batch.loc[mask, cols])


history = (
    pd.concat(chunks, ignore_index=True)
    if chunks
    else pd.DataFrame(columns=cols)
)

history['repo_key'] = history['repo_name'].str.lower()

history['reference_date'] = pd.to_datetime(
    history['committer_date'],
    utc=True,
    errors='coerce'
)

history = history.dropna(
    subset=['reference_date', 'commit_sha']
)

print(
    'Matching GitHub Actions commit records:',
    len(history)
)


# Here we find the latest recorded GitHub Actions commit
# for each repository using its committer date.

latest = history[
    history['reference_date'].eq(
        history.groupby('repo_key')['reference_date'].transform('max')
    )
].drop_duplicates(['repo_key', 'commit_sha'])

# We exclude unclear cases where different commits have
# the same latest recorded date.

ambiguous = latest.duplicated(
    'repo_key',
    keep=False
)

latest = latest[~ambiguous]

anchors = latest.set_index(
    'repo_key'
)['commit_sha'].to_dict()

print(
    'Repositories with recorded GitHub Actions history:',
    len(anchors)
)


# Here we use the GitHub API to find the latest modification
# of each individual workflow within the recorded commit history.
# We did this so that we do not include newer changes outside
# the latest recorded GitHub Actions commit's history.

repo_names = selected.set_index(
    'repo_key'
)['repo_name'].to_dict()

revision_rows = []

for w in tqdm(
    inventory.itertuples(),
    total=len(inventory),
    desc='Finding workflow revisions'
):

    commit_sha = None
    reference_date = None
    anchor_sha = anchors.get(w.repo_key)
    reason = ''

    try:

        if not anchor_sha:
            raise ValueError(
                'No unique recorded repository commit'
            )

        url = (
            API + '/repos/'
            + repo_names[w.repo_key]
            + '/commits'
        )

        def fetch_revision():

            commits = get_json(
                url,
                {
                    'sha': anchor_sha,
                    'path': w.workflow_path,
                    'per_page': 1
                }
            )[0]

            if not commits:
                return None

            return {
                'commit_sha': commits[0]['sha'],
                'reference_date': commits[0]['commit']['committer']['date']
            }

        revision = cached(
            'workflow_revision:'
            + w.repo_key
            + ':' + w.workflow_path
            + ':' + anchor_sha,
            fetch_revision
        )

        if revision is None:
            raise ValueError(
                'No recorded modification for this workflow'
            )

        date = pd.to_datetime(
            revision['reference_date'],
            utc=True,
            errors='coerce'
        )

        if pd.isna(date):
            raise ValueError(
                'Invalid workflow modification date'
            )

        commit_sha = revision['commit_sha']
        reference_date = date

    except Exception as e:

        reason = str(e)

    revision_rows.append([
        w.repo_key,
        w.workflow_path,
        anchor_sha,
        commit_sha,
        reference_date,
        reason
    ])


# Here we combine our workflow inventory with the individual
# workflow commits and their modification dates.

keys = ['repo_key', 'workflow_path']

revisions = pd.DataFrame(
    revision_rows,
    columns=[
        'repo_key',
        'workflow_path',
        'anchor_sha',
        'commit_sha',
        'reference_date',
        'revision_reason'
    ]
)

workflows = inventory.merge(
    revisions,
    on=keys,
    how='left'
)

print(
    'Workflows with a unique latest recorded commit:',
    workflows['commit_sha'].notna().sum()
)

print(
    'Missing or ambiguous commit matches:',
    workflows['commit_sha'].isna().sum()
)

print_table(workflows.head())


# Checking the YAML files and getting the actions
# Here we retrieve the latest recorded workflow and compare
# it with the ZIP copy.
# We did this so that the YAML content matches the commit date.
# We extract external actions from job steps and exclude
# local actions, Docker references and reusable workflows.


def extract_steps(raw):

    doc = yaml.safe_load(raw)

    if not isinstance(doc, dict) or not isinstance(
        doc.get('jobs'),
        dict
    ):
        raise ValueError('Missing or invalid jobs')

    found = []

    for job_name, job in doc['jobs'].items():

        if not isinstance(job, dict):
            raise ValueError('Invalid job')

        for step_number, step in enumerate(
            job.get('steps', []) or [],
            1
        ):

            if not isinstance(step, dict):
                raise ValueError('Invalid step')

            if 'uses' in step:

                found.append((
                    job_name,
                    step_number,
                    str(step['uses'])
                ))

    return found


# Here we check the extraction logic before processing the dataset.

assert extract_steps(
    'jobs: {test: {steps: [{uses: actions/checkout@v3}]}}'
) == [('test', 1, 'actions/checkout@v3')]


action_rows = []
file_rows = []

for w in tqdm(
    workflows.itertuples(),
    total=len(workflows),
    desc='Extracting workflow actions'
):

    status = 'unknown'
    reason = ''
    zip_match = None

    try:

        if pd.isna(w.commit_sha):

            raise ValueError(
                w.revision_reason or 'No unique recorded commit'
            )

        url = (
            API + '/repos/'
            + repo_names[w.repo_key]
            + '/contents/'
            + quote(w.workflow_path, safe='/')
        )

        # Here we retrieve the YAML file at its recorded commit.

        def fetch_file():

            obj = get_json(
                url,
                {'ref': w.commit_sha}
            )[0]

            if obj.get('encoding') != 'base64':
                raise ValueError('Unsupported file encoding')

            return obj['content']

        encoded = cached(
            'yaml:'
            + w.repo_key
            + ':' + w.workflow_path
            + ':' + w.commit_sha,
            fetch_file
        )

        raw = base64.b64decode(encoded)

        zip_match = raw == archive.read(w.zip_member)

        for job, step, uses in extract_steps(raw):

            if uses.startswith(('./', 'docker://')):
                continue

            action_rows.append([
                w.repo_key,
                w.workflow_path,
                w.commit_sha,
                w.reference_date,
                job,
                step,
                uses
            ])

        status = 'parsed'

    except Exception as e:

        reason = str(e)

    file_rows.append([
        w.repo_key,
        w.workflow_path,
        status,
        reason,
        zip_match
    ])


files = pd.DataFrame(
    file_rows,
    columns=[
        'repo_key',
        'workflow_path',
        'file_status',
        'reason',
        'zip_match'
    ]
)

actions = pd.DataFrame(
    action_rows,
    columns=[
        'repo_key',
        'workflow_path',
        'commit_sha',
        'reference_date',
        'job',
        'step',
        'uses'
    ]
)

print(files['file_status'].value_counts())

print(
    'Exact ZIP content matches:',
    files['zip_match'].eq(True).sum()
)

print('External action references:', len(actions))

# Here we display any unresolved workflow files in the terminal.

failed_files = files[
    files['file_status'].ne('parsed')
]

if not failed_files.empty:
    print('Unresolved workflows:')
    print_table(failed_files)

# Here we display workflows whose historical content
# does not exactly match the ZIP copy for further review.

mismatched_files = files[
    files['zip_match'].eq(False)
]

if not mismatched_files.empty:
    print('Workflows that differ from the ZIP copy:')
    print_table(mismatched_files)

assert len(actions), 'No external references extracted.'

print_table(actions.head())


# Part 4: Getting action versions and releases
# Here we separate the action name and version,
# such as actions/checkout and v3.
# We collect stable numbered releases once per action
# to avoid repeated API requests.
# Drafts, prereleases and tag-only versions are not included.

parts = actions['uses'].str.extract(
    r'^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/[^@]+)?@([^@]+)$'
)

actions['action_name'] = parts[0].str.lower()
actions['used_version'] = parts[1]


def number(tag):

    if not isinstance(tag, str) or not re.fullmatch(
        r'v?\d+(?:\.\d+){0,2}',
        tag
    ):
        return None

    return Version(tag.lstrip('v'))


# Here we retrieve the stable releases of each action
# together with their publication dates.
# We need these dates to know which versions were available
# when each workflow was last modified.

def release_history(name):

    url = API + '/repos/' + name + '/releases'

    params = {'per_page': 100}

    rows = []

    while url:

        page, url = get_json(url, params)

        params = None

        for r in page:

            if (
                not r['draft']
                and not r['prerelease']
                and r.get('published_at')
                and number(r['tag_name']) is not None
            ):

                rows.append({
                    'tag': r['tag_name'],
                    'published_at': r['published_at'],
                    'url': r['html_url']
                })

    return rows


releases = {}
errors = []

numbered = actions['used_version'].map(number).notna()

for name in tqdm(
    sorted(
        actions.loc[
            numbered,
            'action_name'
        ].dropna().unique()
    ),
    desc='Collecting action releases'
):

    try:

        releases[name] = cached(
            'releases:' + name,
            lambda: release_history(name)
        )

    except Exception as e:

        errors.append([
            name,
            str(e)
        ])


print('Release histories retrieved:', len(releases))

print('Failed histories:', len(errors))

if errors:

    print_table(
        pd.DataFrame(
            errors,
            columns=['action_name', 'reason']
        )
    )


# Part 5: Checking for outdated actions
# Here we compare the used major version with the latest stable
# major version available on the workflow modification date.
# Minor and patch version gaps are not counted.
# We check that the used version family existed on that date
# before classifying it.

prepared = {}

for name, rows in releases.items():

    prepared[name] = [
        (
            number(r['tag']),
            pd.Timestamp(r['published_at']),
            r['tag']
        )
        for r in rows
    ]


def compare(used, date, history):

    version = number(used)

    # References such as master, main and stable do not
    # directly provide a major version.

    if version is None:

        return [
            'unknown',
            'Unsupported reference',
            None,
            None,
            None
        ]

    precision = len(
        used.lstrip('v').split('.')
    )

    def family(v):

        return (
            v.major,
            v.minor,
            v.micro
        )[:precision]

    # Here we only keep releases that were available
    # on or before the workflow modification date.

    available = [
        r for r in history
        if r[1] <= date
    ]

    matching = [
        r for r in available
        if family(r[0]) == family(version)
    ]

    if not available or not matching:

        return [
            'unknown',
            'No matching stable release at workflow date',
            None,
            None,
            None
        ]

    latest = max(
        available,
        key=lambda r: (r[0], r[1])
    )

    # Here we calculate the difference between the latest
    # available major version and the major version being used.
    # For example, if a workflow uses v3 and v5 is available,
    # the major version gap is 2.

    gap = latest[0].major - version.major

    status = (
        'outdated'
        if gap > 0
        else 'current'
    )

    return [
        status,
        '',
        latest[2],
        latest[1],
        gap
    ]


# Small examples to check our comparison rule.

example = [
    (
        Version('3.0.0'),
        pd.Timestamp('2023-01-01', tz='UTC'),
        'v3.0.0'
    ),
    (
        Version('4.0.0'),
        pd.Timestamp('2024-01-01', tz='UTC'),
        'v4.0.0'
    ),
    (
        Version('5.0.0'),
        pd.Timestamp('2025-01-01', tz='UTC'),
        'v5.0.0'
    )
]

assert compare(
    'v3',
    pd.Timestamp('2024-06-01', tz='UTC'),
    example
)[0:3] == ['outdated', '', 'v4.0.0']

assert compare(
    'v4',
    pd.Timestamp('2024-06-01', tz='UTC'),
    example
)[0] == 'current'

assert compare(
    'v4.0.0',
    pd.Timestamp('2024-06-01', tz='UTC'),
    example + [
        (
            Version('4.1.0'),
            pd.Timestamp('2024-02-01', tz='UTC'),
            'v4.1.0'
        )
    ]
)[0] == 'current'

assert compare(
    'main',
    pd.Timestamp('2024-06-01', tz='UTC'),
    example
)[0] == 'unknown'

assert compare(
    'v3',
    pd.Timestamp('2025-06-01', tz='UTC'),
    example
)[4] == 2


# Here we apply our comparison rule to all extracted actions.

results = []

for row in tqdm(
    actions.itertuples(),
    total=len(actions),
    desc='Comparing action versions'
):

    results.append(
        compare(
            row.used_version,
            row.reference_date,
            prepared.get(row.action_name, [])
        )
    )


columns = [
    'status',
    'classification_reason',
    'latest_version',
    'latest_release_date',
    'major_version_gap'
]

actions[columns] = pd.DataFrame(
    results,
    index=actions.index,
    columns=columns
)

# Here we save the main results of our analysis.

actions.to_csv(
    OUT / 'rq1_results.csv',
    index=False
)

print(actions['status'].value_counts())

print_table(actions.head())


# Part 6: Analyzing the results
# Here we count outdated, current and unknown action references.
# We calculate prevalence using classifiable references
# and report unknown cases separately.
# A workflow is outdated if at least one action is outdated,
# and current if all its external actions are current.
# Unresolved workflows remain unknown.
# Workflows without external actions are not applicable.


def percent(n, d):

    return round(100 * n / d, 2) if d else float('nan')


known = actions[
    actions['status'].isin(['current', 'outdated'])
]

outdated = actions[
    actions['status'].eq('outdated')
].copy()

counts = actions['status'].value_counts().reindex(
    ['outdated', 'current', 'unknown'],
    fill_value=0
)

print(counts)

print(
    'Outdated among classifiable references (%):',
    percent(len(outdated), len(known))
)

print(
    'Minimum confirmed outdated share (%):',
    percent(len(outdated), len(actions))
)

print(
    'Classification coverage (%):',
    percent(len(known), len(actions))
)


# Finding 1: Workflow outdatedness
# Here we check how many workflows contain at least
# one outdated action.

def workflow_status(s):

    if s.eq('outdated').any():
        return 'outdated'

    if s.eq('current').all():
        return 'current'

    return 'unknown'


summary = actions.groupby(keys)['status'].apply(
    workflow_status
).rename('status').reset_index()

wf = files.merge(
    summary,
    on=keys,
    how='left'
)

wf['status'] = wf['status'].fillna(
    'not applicable'
)

wf.loc[
    wf['file_status'].ne('parsed'),
    'status'
] = 'unknown'

wcounts = wf['status'].value_counts().reindex(
    [
        'outdated',
        'current',
        'unknown',
        'not applicable'
    ],
    fill_value=0
)

print(wcounts)

print(
    'Outdated among classifiable workflows (%):',
    percent(
        wcounts['outdated'],
        wcounts['outdated'] + wcounts['current']
    )
)

print(
    'Minimum confirmed outdated workflow share (%):',
    percent(wcounts['outdated'], len(wf))
)

affected = wf.loc[
    wf['status'].eq('outdated'),
    'repo_key'
].nunique()

print(
    'Repositories with confirmed outdated workflows:',
    affected
)

print(
    'Minimum confirmed affected repository share (%):',
    percent(affected, len(selected))
)


# Figure 1: Percentage of workflows with outdated actions.

if wcounts[['outdated', 'current']].sum():

    wcounts[['outdated', 'current']].rename(
        index={
            'outdated': 'Outdated',
            'current': 'Major-current'
        }
    ).plot.pie(
        autopct='%1.1f%%',
        title='Workflow outdatedness'
    )

else:

    plt.text(
        .5,
        .5,
        'No classifiable workflows',
        ha='center'
    )

    plt.axis('off')

plt.ylabel('')
plt.tight_layout()

plt.savefig(
    OUT / 'figure1_workflow_outdatedness.png',
    dpi=160
)

plt.close()


# Finding 2: Action dependency outdatedness
# Here we show the percentage of classifiable action references
# that use outdated major versions.

if len(known):

    counts[['outdated', 'current']].rename(
        index={
            'outdated': 'Outdated',
            'current': 'Major-current'
        }
    ).plot.pie(
        autopct='%1.1f%%',
        title='Action reference outdatedness'
    )

else:

    plt.text(
        .5,
        .5,
        'No classifiable references',
        ha='center'
    )

    plt.axis('off')

plt.ylabel('')
plt.tight_layout()

plt.savefig(
    OUT / 'figure2_action_outdatedness.png',
    dpi=160
)

plt.close()


# Finding 3: Extent of outdatedness
# Here we measure how far behind outdated actions are
# using the difference between their major versions.
# We only include actions classified as outdated.

gaps = pd.to_numeric(
    outdated['major_version_gap'],
    errors='coerce'
)

print('Major version gap:')

print(gaps.describe())


# Figure 3: Number of major versions behind.
# Here we group actions that are three or more versions
# behind into one category.

gap_counts = pd.Series({
    '1': int(gaps.eq(1).sum()),
    '2': int(gaps.eq(2).sum()),
    '3+': int(gaps.ge(3).sum())
})

print('Major version gap distribution:')
print(gap_counts)

if len(outdated):

    ax = gap_counts.plot.bar(
        title='Major versions behind',
        rot=0
    )

    # Here we display the number and percentage of outdated
    # references in each category.

    labels = [
        f'{n} ({percent(n, len(outdated)):.1f}%)'
        for n in gap_counts
    ]

    ax.bar_label(
        ax.containers[0],
        labels=labels,
        padding=3
    )

    ax.set_ylim(
        0,
        gap_counts.max() * 1.2
    )

    plt.xlabel('Major version gap')
    plt.ylabel('Number of outdated references')

else:

    plt.title('Major versions behind')

    plt.text(
        .5,
        .5,
        'No outdated action references',
        ha='center'
    )

    plt.axis('off')

plt.tight_layout()

plt.savefig(
    OUT / 'figure3_major_gap.png',
    dpi=160
)

plt.close()


# Part 7: Saving the results
# Here we save the outdated cases that can be used
# for our next research questions.
# We also display the summary statistics in the terminal.
# Historical cases must be checked again before testing updates.

outdated.to_csv(
    OUT / 'outdated_cases.csv',
    index=False
)

metrics = {

    'candidate_repositories':
        len(candidates),

    'eligible_repositories':
        len(selected),

    'unknown_repository_eligibility':
        int(checks['eligibility'].eq('unknown').sum()),

    'repositories_with_archive_workflows':
        inventory['repo_key'].nunique(),

    'archived_workflows':
        len(wf),

    'parsed_workflows':
        int(files['file_status'].eq('parsed').sum()),

    'exact_zip_matches':
        int(files['zip_match'].eq(True).sum()),

    'zip_mismatches':
        int(files['zip_match'].eq(False).sum()),

    'unknown_workflows':
        int(wcounts['unknown']),

    'classifiable_workflows':
        int(wcounts['outdated'] + wcounts['current']),

    'outdated_workflows':
        int(wcounts['outdated']),

    'major_current_workflows':
        int(wcounts['current']),

    'not_applicable_workflows':
        int(wcounts['not applicable']),

    'workflow_outdatedness_pct':
        percent(
            wcounts['outdated'],
            wcounts['outdated'] + wcounts['current']
        ),

    'minimum_workflow_outdatedness_pct':
        percent(wcounts['outdated'], len(wf)),

    'affected_repositories':
        affected,

    'minimum_affected_repository_pct':
        percent(affected, len(selected)),

    'external_references':
        len(actions),

    'classifiable_references':
        len(known),

    'unknown_references':
        int(counts['unknown']),

    'outdated_references':
        len(outdated),

    'major_current_references':
        int(counts['current']),

    'dependency_outdatedness_pct':
        percent(len(outdated), len(known)),

    'minimum_dependency_outdatedness_pct':
        percent(len(outdated), len(actions)),

    'classification_coverage_pct':
        percent(len(known), len(actions)),

    'gap_1':
        int(gaps.eq(1).sum()),

    'gap_1_pct':
        percent(gaps.eq(1).sum(), len(outdated)),

    'gap_2':
        int(gaps.eq(2).sum()),

    'gap_2_pct':
        percent(gaps.eq(2).sum(), len(outdated)),

    'gap_3_plus':
        int(gaps.ge(3).sum()),

    'gap_3_plus_pct':
        percent(gaps.ge(3).sum(), len(outdated)),

    'mean_major_version_gap':
        gaps.mean(),

    'median_major_version_gap':
        gaps.median(),

    'std_major_version_gap':
        gaps.std(),

    'min_major_version_gap':
        gaps.min(),

    'max_major_version_gap':
        gaps.max()
}

metrics_table = pd.DataFrame(
    metrics.items(),
    columns=['metric', 'value']
)

print('\nRQ1 Summary Results')
print_table(metrics_table)

print('\nResults saved in:', OUT)
