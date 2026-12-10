"""Agentic KG framework for field-level land-use prediction (Utah).

Every Utah farm field and year is a node; its land-use labels (active vs. fallow, irrigation method, crop group)
are known for some nodes and missing for others. A base model predicts from satellite embeddings; an agent
chooses which hydrology / water-right checks to read from the knowledge graph; a frozen additive update model
turns each answer into a push on the log-odds; an outer loop re-reads neighbours' predictions.

Run `python -m agkg --help` for the steps. Everything reads the Parquet graph written by
scripts/build_utah_simple.py and writes to <graph>/agkg/ (or --work).
"""
