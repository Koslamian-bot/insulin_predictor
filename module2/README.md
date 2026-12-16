# `module2/` Package — Logical Research Modules 2 & 3

This Python package implements **both** semantic/knowledge-graph layers of the six-module research methodology:

- **Logical Module 2 (OWL 2 Ontology & RDFLib Knowledge Population):**
  - `ontology/schema_types.py`, `ontology/ontology_parser.py`, `ontology/ontology_validator.py`
  - `mapping/mapper.py` (RDF triple generation over `diabetes_insulin_ontology.owl`)
  - `pipeline/rdf_pipeline.py` (executed via `python run_module2_rdf.py`, writes `data/module2_corrected/`)
- **Logical Module 3 (NetworkX Knowledge Graphs & PyTorch Geometric Conversion):**
  - `graph/nx_knowledge_graph.py` (`CorrectedWindowSlicer`, `CorrectedNetworkXGraphBuilder`, `CorrectedPyGConverter`, `CorrectedGraphValidator`)
  - `pipeline/corrected_graph_pipeline.py` (executed via `python run_module3_graphs.py`, writes `data/module3_corrected/`)
  - *(Legacy baseline graph builders are preserved cleanly in `graph/graph_builder.py`, `pipeline/graph_pipeline.py`, and `dataset/`.)*
