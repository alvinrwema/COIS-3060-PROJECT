# COIS 3060H Group Project

This repository contains our group project for COIS 3060H. Our project mainly studies outdated GitHub Actions dependencies in Python projects.

## Research Questions

Our project focuses on three research questions:

- **RQ1:** How common are outdated major versions of GitHub Actions in Python repositories, and how outdated are they?
- **RQ2:** How effective are AI coding agents compared to Dependabot in resolving outdated GitHub Actions dependencies in Python projects?
- **RQ3:** How effective are AI coding agents in resolving unsuccessful dependency updates proposed by Dependabot in GitHub Actions workflows?

## Project Structure

```text
.
├── code/                  # The Python scripts we use for the analysis
├── data/                  # Project data files
├── results/               # Analysis results and figures
├── requirements.txt       # Required Python packages
└── README.md              # Project information
```

## Current Progress

RQ1 is the main completed part of our project so far. Its Python script is included in this repository.

For now, we ran the script for RQ1 using a pilot sample of 250 repositories. This was mainly because of GitHub API rate limits, which  could have increased the time required to collect and process the data. Also, we spent more time on debugging compared to the  collection process.
so given the limited time we have till submission,we ran the analysis  on 250 repos insetead of the full dataset since that could have taken over three hours.

The 250-repository results are included here but we will definelty use the entire dataset as the results for rq1 in the next deliverable(presentation).

RQ2 and RQ3 are still in progress but in the presentation and report we will be finished with all the results and scripts for these RQ'S

## Setup

Clone the repository:

```bash
git clone https://github.com/alvinrwema/COIS-3060-PROJECT.git
cd COIS-3060-PROJECT
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the main project folder and add your GitHub token:

```text
GITHUB_TOKEN=your_github_token
```

A GitHub token is needed to access the GitHub API. Keep your `.env` file private and do not upload it to GitHub.

## Running RQ1

To run the current pilot analysis on 250 repositories, use:

```bash
python -u code/rq_1.py --pilot 250
```

The results and figures will be saved in:

```text
results/pilot_250/
```

More results and updates will be added as work on the full dataset, RQ2, and RQ3 continues.
