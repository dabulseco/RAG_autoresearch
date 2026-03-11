"""
create_benchmark.py  —  BENCHMARK DATA GENERATOR
==================================================
Generates synthetic STEM corpus documents and retrieval questions
for each discipline. Run this ONCE before starting experiments.

In a real deployment, replace the synthetic text with actual
STEM textbook content, OpenStax chapters, course notes, etc.

Usage:
    python create_benchmark.py

Output:
    benchmark_data/
        biology/corpus.json + questions.json
        chemistry/corpus.json + questions.json
        physics/corpus.json + questions.json
        environmental_science/corpus.json + questions.json
        computer_science/corpus.json + questions.json

Author: Dylan / KapCC AI Lab
"""

import json
import random
from pathlib import Path

# ─────────────────────────────────────────────
# SYNTHETIC CONTENT TEMPLATES
# Replace these with real textbook passages for production use.
# Each entry: (source_id, text_content)
# ─────────────────────────────────────────────

DISCIPLINE_CONTENT = {

    "biology": [
        ("bio_001", """Cellular respiration is the process by which cells convert glucose and oxygen
        into ATP, carbon dioxide, and water. The process occurs in three main stages:
        glycolysis (in the cytoplasm), the Krebs cycle (in the mitochondrial matrix),
        and the electron transport chain (inner mitochondrial membrane). A single glucose
        molecule yields approximately 36-38 ATP molecules under aerobic conditions.
        The mitochondria are often called the powerhouse of the cell because of their
        central role in ATP production through oxidative phosphorylation."""),

        ("bio_002", """DNA replication is a semiconservative process in which each strand of the
        double helix serves as a template for a new complementary strand. The process
        begins at origins of replication and requires DNA polymerase, primase, helicase,
        and ligase. Helicase unwinds the double helix while primase synthesizes short
        RNA primers. DNA polymerase extends the new strand in the 5' to 3' direction.
        The leading strand is synthesized continuously while the lagging strand is
        made in discontinuous Okazaki fragments."""),

        ("bio_003", """Photosynthesis occurs in two stages: the light-dependent reactions (thylakoid
        membrane) and the light-independent reactions or Calvin cycle (stroma).
        In the light reactions, water is split, oxygen is released, and NADPH and ATP
        are produced. The Calvin cycle uses these products to fix CO2 into glucose
        via the enzyme RuBisCO. The overall equation is:
        6CO2 + 6H2O + light energy → C6H12O6 + 6O2.
        C4 plants like corn and sugarcane have evolved mechanisms to concentrate CO2
        around RuBisCO, reducing photorespiration in hot, dry climates."""),

        ("bio_004", """Meiosis is a specialized form of cell division that produces four haploid
        daughter cells from one diploid parent cell. It consists of two rounds of
        division: meiosis I (reductive division, homologs separate) and meiosis II
        (equatorial division, sister chromatids separate). Crossing over during
        prophase I creates genetic variation by exchanging segments between homologous
        chromosomes. Independent assortment of chromosomes provides additional variation.
        Errors in meiosis, such as non-disjunction, can lead to aneuploidy conditions
        like Down syndrome (trisomy 21)."""),

        ("bio_005", """The immune system consists of innate and adaptive branches. The innate immune
        system provides immediate, non-specific defense using physical barriers, phagocytes,
        and natural killer cells. The adaptive immune system mounts a specific response
        mediated by B lymphocytes (humoral immunity, antibody production) and T lymphocytes
        (cell-mediated immunity). B cells differentiate into plasma cells that secrete
        antibodies, while cytotoxic T cells directly kill infected cells. Memory cells
        formed after primary exposure allow rapid secondary responses — the basis of
        vaccination and long-term immunity."""),
    ],

    "chemistry": [
        ("chem_001", """Le Chatelier's Principle states that when a system at equilibrium is disturbed,
        it will shift to counteract the disturbance. Increasing reactant concentration
        shifts the equilibrium toward products; increasing product concentration shifts
        it toward reactants. Increasing pressure favors the side with fewer moles of gas.
        For an endothermic reaction, increasing temperature shifts equilibrium toward
        products; for exothermic reactions, it shifts toward reactants. The equilibrium
        constant Keq remains unchanged by concentration or pressure changes but is
        temperature-dependent."""),

        ("chem_002", """Electronegativity is a measure of an atom's tendency to attract electrons in
        a chemical bond. The Pauling scale is most commonly used. Fluorine has the
        highest electronegativity (4.0) while cesium and francium have the lowest (~0.7).
        Electronegativity difference between bonded atoms determines bond polarity:
        differences < 0.5 indicate nonpolar covalent, 0.5–1.7 polar covalent, and
        > 1.7 ionic character. Electronegativity generally increases across a period
        and decreases down a group in the periodic table due to effective nuclear charge
        and atomic radius trends."""),

        ("chem_003", """Organic chemistry reaction mechanisms describe the step-by-step process of
        bond breaking and forming. Nucleophilic substitution reactions include SN1
        (unimolecular, two-step, carbocation intermediate, racemization) and SN2
        (bimolecular, concerted, backside attack, inversion of configuration). Elimination
        reactions (E1 and E2) compete with substitution depending on substrate, nucleophile
        strength, and temperature. Markovnikov's rule predicts that in electrophilic
        addition to alkenes, the electrophile adds to the carbon bearing the greater
        number of hydrogen atoms."""),

        ("chem_004", """Acids and bases can be defined by Arrhenius (H+/OH- producers), Brønsted-Lowry
        (proton donor/acceptor), or Lewis (electron pair acceptor/donor) definitions.
        The pH scale measures hydrogen ion concentration: pH = -log[H+]. Strong acids
        (HCl, H2SO4, HNO3) dissociate completely; weak acids partially dissociate with
        Ka < 1. Buffer solutions resist pH changes by containing a weak acid and its
        conjugate base. The Henderson-Hasselbalch equation (pH = pKa + log[A-]/[HA])
        calculates buffer pH and is essential for biological buffer system calculations."""),

        ("chem_005", """Quantum mechanical model of the atom uses four quantum numbers to describe
        electron states: principal (n, energy level), angular momentum (l, subshell shape),
        magnetic (ml, orbital orientation), and spin (ms, ±1/2). The Pauli exclusion
        principle states no two electrons can have identical sets of quantum numbers.
        Hund's rule requires orbitals of equal energy to each receive one electron
        before pairing. Aufbau principle fills orbitals in order of increasing energy.
        Electron configuration notation and orbital diagrams describe atomic electronic
        structure and predict chemical reactivity and magnetic properties."""),
    ],

    "physics": [
        ("phys_001", """Newton's three laws of motion form the foundation of classical mechanics.
        First law (inertia): an object remains at rest or in uniform motion unless acted
        on by a net force. Second law: F = ma (net force equals mass times acceleration).
        Third law: every action has an equal and opposite reaction. These laws apply
        in inertial reference frames. When velocities approach the speed of light,
        relativistic corrections become necessary. Newton's law of universal gravitation
        states F = Gm1m2/r², where G is 6.674×10⁻¹¹ N·m²/kg²."""),

        ("phys_002", """Thermodynamics describes energy transformations through four fundamental laws.
        Zeroth law defines thermal equilibrium. First law: energy is conserved (ΔU = Q - W).
        Second law: entropy of an isolated system increases (ΔS ≥ 0); heat flows
        spontaneously from hot to cold. Third law: absolute zero (0 K) cannot be reached
        in a finite number of steps; entropy of a perfect crystal at 0 K is zero.
        Carnot efficiency (η = 1 - Tc/Th) gives the maximum theoretical efficiency
        for a heat engine operating between two temperature reservoirs."""),

        ("phys_003", """Electromagnetic waves are transverse waves consisting of oscillating electric
        and magnetic fields perpendicular to each other and to the direction of propagation.
        They travel at c = 3×10⁸ m/s in vacuum. The electromagnetic spectrum spans:
        radio waves (longest wavelength) → microwaves → infrared → visible light →
        ultraviolet → X-rays → gamma rays (shortest wavelength, highest energy).
        Energy E = hf = hc/λ where h is Planck's constant (6.626×10⁻³⁴ J·s).
        Maxwell's equations unify electricity and magnetism and predict electromagnetic
        radiation."""),

        ("phys_004", """Special relativity, proposed by Einstein in 1905, is based on two postulates:
        (1) the laws of physics are the same in all inertial frames, and (2) the speed
        of light in vacuum is constant for all observers. Key consequences include:
        time dilation (Δt' = γΔt), length contraction (L' = L/γ), and mass-energy
        equivalence (E = mc²). The Lorentz factor γ = 1/√(1-v²/c²) becomes significant
        only at velocities approaching c. Relativistic momentum p = γmv replaces
        classical momentum at high speeds."""),

        ("phys_005", """Wave-particle duality is a central concept of quantum mechanics. The de Broglie
        wavelength λ = h/p applies to all matter. Heisenberg's uncertainty principle
        states that Δx·Δp ≥ ℏ/2 and ΔE·Δt ≥ ℏ/2 — position and momentum cannot both
        be known precisely simultaneously. The Schrödinger equation (iℏ∂Ψ/∂t = ĤΨ)
        describes quantum state evolution. The Copenhagen interpretation treats the wave
        function as a probability amplitude; measurement collapses it to a definite state.
        Quantum tunneling allows particles to cross classically forbidden energy barriers."""),
    ],

    "environmental_science": [
        ("env_001", """The carbon cycle describes the movement of carbon through Earth's spheres.
        Carbon is stored in the atmosphere (CO2, CH4), oceans (dissolved CO2, carbonates),
        lithosphere (fossil fuels, sedimentary rock), and biosphere (organic compounds).
        Photosynthesis removes atmospheric CO2; respiration and combustion release it.
        Ocean uptake absorbs ~25% of anthropogenic CO2 emissions but causes ocean
        acidification (pH decrease ~0.1 units since pre-industrial times). Permafrost
        thaw releases large quantities of stored methane, a greenhouse gas 25× more
        potent than CO2 over 100 years."""),

        ("env_002", """Biodiversity encompasses genetic, species, and ecosystem diversity. The current
        extinction rate is estimated at 1,000× the natural background rate, constituting
        the sixth mass extinction event. Key drivers include habitat destruction (primary),
        invasive species, overexploitation, pollution, and climate change (HIPCO framework).
        Island biogeography theory (MacArthur & Wilson) relates species richness to island
        area and isolation. Biodiversity hotspots — 36 regions covering only 2.5% of
        Earth's surface — contain over 50% of the world's endemic plant species and are
        disproportionately threatened."""),

        ("env_003", """The nitrogen cycle involves fixation, nitrification, assimilation, ammonification,
        and denitrification. Biological nitrogen fixation converts N2 to NH3, carried
        out by Rhizobium bacteria in legume root nodules and free-living diazotrophs.
        Industrial Haber-Bosch process fixes ~120 million tonnes N/year for agriculture.
        Excessive nitrogen from fertilizer runoff causes eutrophication — algal blooms
        deplete oxygen, creating hypoxic dead zones (>400 globally). Nitrous oxide (N2O)
        is a greenhouse gas 298× more potent than CO2 and a major stratospheric ozone
        depleting substance."""),

        ("env_004", """Climate change is driven primarily by increasing atmospheric greenhouse gas
        concentrations from anthropogenic sources. Global mean surface temperature has
        risen ~1.1°C above pre-industrial levels. Key impacts include: Arctic sea ice
        decline (~13% per decade), sea level rise (3.3 mm/year average), increased
        frequency of extreme weather events, shifting precipitation patterns, and coral
        bleaching. The IPCC AR6 report projects 1.5–4.4°C warming by 2100 depending on
        emission pathways (SSP1-2.6 to SSP5-8.5). Carbon budgets remaining for 1.5°C
        are approximately 300–500 GtCO2."""),

        ("env_005", """Sustainable development balances economic development, social equity, and
        environmental protection (Brundtland Commission, 1987: "meeting the needs of
        the present without compromising future generations"). The UN Sustainable
        Development Goals (17 SDGs, 2030 Agenda) provide a global framework.
        Circular economy principles aim to eliminate waste through product redesign,
        material recovery, and biological cycles. Life cycle assessment (LCA) quantifies
        environmental impacts from raw material extraction through end-of-life disposal.
        Hawaii's ahupuaʻa system represents an indigenous model of sustainable watershed
        management that integrated resource use across ecological zones."""),
    ],

    "computer_science": [
        ("cs_001", """Big O notation describes algorithm time and space complexity as input size grows.
        O(1) constant time (hash table lookup); O(log n) logarithmic (binary search);
        O(n) linear (linear search); O(n log n) linearithmic (merge sort, heap sort);
        O(n²) quadratic (bubble sort, naive matrix multiply); O(2ⁿ) exponential
        (brute-force subset enumeration). Space complexity follows similar notation.
        Best, average, and worst-case complexities may differ (quicksort: O(n log n)
        average, O(n²) worst). Amortized analysis averages cost over sequences of
        operations (dynamic array append: O(1) amortized)."""),

        ("cs_002", """Machine learning algorithms learn patterns from data without explicit programming.
        Supervised learning uses labeled examples (classification, regression); unsupervised
        learning finds structure in unlabeled data (clustering, dimensionality reduction);
        reinforcement learning optimizes cumulative reward through trial and error.
        Key algorithms: linear/logistic regression, decision trees, random forests,
        support vector machines, k-nearest neighbors, and neural networks. Overfitting
        occurs when a model memorizes training data, degrading generalization. Techniques
        to prevent it include regularization (L1/L2), dropout, cross-validation,
        and early stopping."""),

        ("cs_003", """Retrieval-Augmented Generation (RAG) combines information retrieval with
        large language model generation. A query is converted to an embedding vector,
        which is used to retrieve semantically similar documents from a vector database.
        Retrieved context is prepended to the LLM prompt to ground its response in
        factual source material. Key components: embedding model (encodes text),
        vector store (FAISS, Pinecone, Chroma), retriever (dense, sparse, hybrid),
        and generator (LLM). RAG reduces hallucination, enables domain-specific
        knowledge without fine-tuning, and allows real-time knowledge updates."""),

        ("cs_004", """Graph data structures represent relationships between entities as nodes (vertices)
        and edges. Graphs can be directed or undirected, weighted or unweighted.
        Breadth-first search (BFS) explores nodes level by level using a queue: O(V+E).
        Depth-first search (DFS) uses a stack or recursion: O(V+E). Dijkstra's algorithm
        finds shortest paths in weighted graphs with non-negative edges: O((V+E) log V).
        Minimum spanning tree algorithms: Prim's and Kruskal's, both O(E log E).
        Applications include social networks, routing protocols, dependency resolution,
        and knowledge graphs."""),

        ("cs_005", """Database systems manage structured data using SQL (relational) or NoSQL approaches.
        Relational databases use tables with schemas; ACID properties ensure correctness:
        Atomicity, Consistency, Isolation, Durability. SQL operations: SELECT, JOIN,
        GROUP BY, aggregate functions. NoSQL databases trade consistency for scalability:
        document stores (MongoDB), key-value stores (Redis), column-family (Cassandra),
        graph databases (Neo4j). CAP theorem: distributed systems can guarantee only
        two of Consistency, Availability, Partition tolerance. Indexing (B-tree, hash)
        dramatically improves query performance on large tables."""),
    ],
}


# ─────────────────────────────────────────────
# QUESTION TEMPLATES
# One retrieval question per document.
# relevant_source must match the doc's source_id exactly.
# ─────────────────────────────────────────────

BENCHMARK_QUESTIONS = {
    "biology": [
        {"query": "How is ATP produced in mitochondria during cellular respiration?", "relevant_source": "bio_001"},
        {"query": "What enzymes are needed for DNA replication and what do they do?", "relevant_source": "bio_002"},
        {"query": "What happens during the light-dependent reactions of photosynthesis?", "relevant_source": "bio_003"},
        {"query": "How does crossing over during meiosis create genetic variation?", "relevant_source": "bio_004"},
        {"query": "How do B cells and T cells differ in immune response?", "relevant_source": "bio_005"},
    ],
    "chemistry": [
        {"query": "How does changing temperature affect a chemical equilibrium?", "relevant_source": "chem_001"},
        {"query": "What is electronegativity and how does it relate to bond type?", "relevant_source": "chem_002"},
        {"query": "What is the difference between SN1 and SN2 reactions?", "relevant_source": "chem_003"},
        {"query": "How does the Henderson-Hasselbalch equation relate to buffers?", "relevant_source": "chem_004"},
        {"query": "What do quantum numbers describe about electrons in atoms?", "relevant_source": "chem_005"},
    ],
    "physics": [
        {"query": "What is Newton's second law and how is it applied?", "relevant_source": "phys_001"},
        {"query": "What does the second law of thermodynamics say about entropy?", "relevant_source": "phys_002"},
        {"query": "How does electromagnetic wave energy relate to frequency and wavelength?", "relevant_source": "phys_003"},
        {"query": "What is time dilation in special relativity?", "relevant_source": "phys_004"},
        {"query": "What does Heisenberg's uncertainty principle state?", "relevant_source": "phys_005"},
    ],
    "environmental_science": [
        {"query": "How does ocean acidification relate to the carbon cycle?", "relevant_source": "env_001"},
        {"query": "What are the main drivers of biodiversity loss today?", "relevant_source": "env_002"},
        {"query": "How does nitrogen fertilizer runoff cause eutrophication?", "relevant_source": "env_003"},
        {"query": "What does the IPCC project for temperature rise by 2100?", "relevant_source": "env_004"},
        {"query": "How does the Hawaiian ahupuaʻa system relate to sustainable resource management?", "relevant_source": "env_005"},
    ],
    "computer_science": [
        {"query": "What is the time complexity of binary search?", "relevant_source": "cs_001"},
        {"query": "How does regularization prevent overfitting in machine learning?", "relevant_source": "cs_002"},
        {"query": "How does RAG reduce hallucination in language models?", "relevant_source": "cs_003"},
        {"query": "How does Dijkstra's algorithm find shortest paths?", "relevant_source": "cs_004"},
        {"query": "What are ACID properties in database systems?", "relevant_source": "cs_005"},
    ],
}


# ─────────────────────────────────────────────
# MAIN: GENERATE BENCHMARK DATA
# ─────────────────────────────────────────────

def main():
    benchmark_dir = Path("./benchmark_data")

    for discipline, docs in DISCIPLINE_CONTENT.items():
        disc_dir = benchmark_dir / discipline
        disc_dir.mkdir(parents=True, exist_ok=True)

        # Build corpus.json
        corpus = [
            {"text": text.strip(), "source": source_id, "discipline": discipline}
            for source_id, text in docs
        ]
        with open(disc_dir / "corpus.json", "w") as f:
            json.dump(corpus, f, indent=2)

        # Build questions.json
        questions = BENCHMARK_QUESTIONS[discipline]
        with open(disc_dir / "questions.json", "w") as f:
            json.dump(questions, f, indent=2)

        print(f"[{discipline}] wrote {len(corpus)} documents, {len(questions)} questions")

    print("\nBenchmark data ready. You can now run experiments:")
    print("  python run_experiment.py --id baseline --notes 'initial hybrid run'")


if __name__ == "__main__":
    main()
