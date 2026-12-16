"""
OWL 2 / RDF Structural Ontology Validator.

Verifies classes, object properties, datatype properties, domain/range declarations,
class hierarchy acyclicity, inverse declarations, and XSD datatypes parsed via RDFLib.
NOTE: Performs structural RDF/OWL schema validation only (does NOT invoke an external DL reasoner).
"""

import json
import os
from typing import Dict, Any, List, Tuple
from rdflib.namespace import XSD

from module2.ontology.ontology_parser import OntologyParser, OntologySchema
from module2.ontology.schema_types import ONTOLOGY_CLASSES, ONTOLOGY_PROPERTIES


VALID_XSD_DATATYPES = {
    str(XSD.string),
    str(XSD.float),
    str(XSD.double),
    str(XSD.integer),
    str(XSD.boolean),
    str(XSD.dateTime),
}


class OntologyValidator:
    """
    Validates structural consistency of the diabetes OWL 2 ontology.
    """

    def __init__(self, ontology_path: str = "diabetes_insulin_ontology.owl"):
        self.ontology_path = ontology_path
        self.parser = OntologyParser(ontology_path)

    @staticmethod
    def _local_name(uri_str: str) -> str:
        if not uri_str:
            return ""
        if "#" in uri_str:
            return uri_str.split("#")[-1]
        return uri_str.split("/")[-1]

    def validate(self) -> Dict[str, Any]:
        """Run full structural validation on the OWL 2 ontology."""
        schema: OntologySchema = self.parser.parse()
        issues: List[str] = []

        # 1. Expected classes & properties
        missing_classes = sorted(ONTOLOGY_CLASSES - schema.classes)
        if missing_classes:
            issues.append(f"Missing expected classes: {missing_classes}")

        all_props = set(schema.object_properties.keys()) | set(schema.datatype_properties.keys())
        missing_props = sorted(ONTOLOGY_PROPERTIES - all_props)
        if missing_props:
            issues.append(f"Missing expected properties: {missing_props}")

        # 2. Subclass hierarchy acyclicity check
        for cls_name in schema.classes:
            visited = set()
            cur = cls_name
            while cur in schema.superclass_map:
                parent = schema.superclass_map[cur]
                if parent not in schema.classes:
                    issues.append(f"Class '{cur}' has undeclared superclass '{parent}'")
                if parent in visited or parent == cls_name:
                    issues.append(f"Cycle detected in class hierarchy involving '{cls_name}'")
                    break
                visited.add(parent)
                cur = parent

        # 3. Object property domain & range validation
        obj_prop_details: List[Dict[str, Any]] = []
        for pname, meta in sorted(schema.object_properties.items()):
            dom_cls = self._local_name(meta.domain)
            rng_cls = self._local_name(meta.range_uri)
            dom_ok = dom_cls in schema.classes
            rng_ok = rng_cls in schema.classes
            if not dom_ok:
                issues.append(f"ObjectProperty '{pname}' has invalid/missing domain '{meta.domain}'")
            if not rng_ok:
                issues.append(f"ObjectProperty '{pname}' has invalid/missing range '{meta.range_uri}'")
            if meta.inverse_of and meta.inverse_of not in schema.object_properties:
                issues.append(f"ObjectProperty '{pname}' declares inverseOf unknown '{meta.inverse_of}'")
            obj_prop_details.append({
                "property": pname,
                "domain": dom_cls,
                "range": rng_cls,
                "inverse_of": meta.inverse_of,
                "characteristics": meta.characteristics,
                "valid": dom_ok and rng_ok,
            })

        # 4. Datatype property domain & XSD range validation
        data_prop_details: List[Dict[str, Any]] = []
        for pname, meta in sorted(schema.datatype_properties.items()):
            dom_cls = self._local_name(meta.domain)
            dom_ok = dom_cls in schema.classes
            rng_ok = bool(meta.range_uri and meta.range_uri in VALID_XSD_DATATYPES)
            if not dom_ok:
                issues.append(f"DatatypeProperty '{pname}' has invalid/missing domain '{meta.domain}'")
            if not rng_ok:
                issues.append(f"DatatypeProperty '{pname}' has invalid/unsupported XSD range '{meta.range_uri}'")
            data_prop_details.append({
                "property": pname,
                "domain": dom_cls,
                "range": self._local_name(meta.range_uri),
                "range_uri": meta.range_uri,
                "valid": dom_ok and rng_ok,
            })

        return {
            "status": "PASS" if len(issues) == 0 else "FAIL",
            "ontology_path": self.ontology_path,
            "ontology_uri": schema.ontology_uri,
            "classes_count": len(schema.classes),
            "classes": sorted(schema.classes),
            "subclass_hierarchy": schema.subclass_hierarchy,
            "object_properties_count": len(schema.object_properties),
            "object_properties": obj_prop_details,
            "datatype_properties_count": len(schema.datatype_properties),
            "datatype_properties": data_prop_details,
            "automated_dl_reasoner_executed": False,
            "validation_scope": "Structural RDF/OWL 2 schema verification via RDFLib (classes, domains, ranges, datatypes, acyclicity)",
            "issues": issues,
        }

    def save_reports(self, output_dir: str) -> Tuple[str, str]:
        """Write JSON and Markdown ontology validation reports into output_dir."""
        os.makedirs(output_dir, exist_ok=True)
        res = self.validate()

        json_path = os.path.join(output_dir, "ontology_validation_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

        md_lines = [
            "# OWL 2 Ontology Structural Validation Report",
            "",
            f"- **Ontology File:** `{self.ontology_path}`",
            f"- **Ontology URI:** `{res['ontology_uri']}`",
            f"- **Validation Status:** `{res['status']}`",
            f"- **Validation Scope:** {res['validation_scope']}",
            f"- **Automated DL Reasoner Executed (HermiT/Pellet):** `{res['automated_dl_reasoner_executed']}`",
            "",
            "## Summary Counts",
            f"- **OWL Classes:** {res['classes_count']}",
            f"- **Object Properties:** {res['object_properties_count']}",
            f"- **Datatype Properties:** {res['datatype_properties_count']}",
            f"- **Structural Issues Detected:** {len(res['issues'])}",
            "",
            "## Object Properties",
            "| Property | Domain | Range | Inverse Of | Characteristics | Valid |",
            "|---|---|---|---|---|---|",
        ]
        for op in res["object_properties"]:
            md_lines.append(
                f"| `{op['property']}` | `{op['domain']}` | `{op['range']}` | "
                f"`{op['inverse_of'] or '-'}` | `{', '.join(op['characteristics']) or '-'}` | `{op['valid']}` |"
            )

        md_lines.extend([
            "",
            "## Datatype Properties",
            "| Property | Domain | XSD Range | Valid |",
            "|---|---|---|---|",
        ])
        for dp in res["datatype_properties"]:
            md_lines.append(
                f"| `{dp['property']}` | `{dp['domain']}` | `xsd:{dp['range']}` | `{dp['valid']}` |"
            )

        if res["issues"]:
            md_lines.extend(["", "## Issues"])
            for iss in res["issues"]:
                md_lines.append(f"- {iss}")

        md_path = os.path.join(output_dir, "ontology_validation_report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

        return md_path, json_path
