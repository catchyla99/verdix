import re

# Old code → new code name mapping
CODE_NAMES = {
    "IPC": "BNS (Bharatiya Nyaya Sanhita 2023)",
    "CrPC": "BNSS (Bharatiya Nagarik Suraksha Sanhita 2023)",
    "IEA": "BSA (Bharatiya Sakshya Adhiniyam 2023)",
    "Indian Penal Code": "Bharatiya Nyaya Sanhita (BNS) 2023",
    "Code of Criminal Procedure": "Bharatiya Nagarik Suraksha Sanhita (BNSS) 2023",
    "Indian Evidence Act": "Bharatiya Sakshya Adhiniyam (BSA) 2023",
}

# Key IPC section → BNS section mappings
SECTION_MAP = {
    "IPC 302": "BNS Section 103 (Murder)",
    "IPC 376": "BNS Section 64 (Rape)",
    "IPC 420": "BNS Section 318 (Cheating)",
    "IPC 307": "BNS Section 109 (Attempt to Murder)",
    "IPC 323": "BNS Section 115 (Voluntarily Causing Hurt)",
    "IPC 498A": "BNS Section 85 (Cruelty by Husband)",
    "IPC 304B": "BNS Section 80 (Dowry Death)",
    "IPC 379": "BNS Section 303 (Theft)",
    "IPC 395": "BNS Section 310 (Dacoity)",
    "IPC 120B": "BNS Section 61 (Criminal Conspiracy)",
    "IPC 406": "BNS Section 316 (Criminal Breach of Trust)",
    "IPC 354": "BNS Section 74 (Assault on Woman)",
    "IPC 377": "BNS Section 38 (Unnatural Offences)",
    "IPC 500": "BNS Section 356 (Defamation)",
}


def enrich_query(query: str) -> str:
    notes = []
    for old, new in SECTION_MAP.items():
        if re.search(re.escape(old), query, re.IGNORECASE):
            notes.append(f"{old} is now {new}")
    if notes:
        return query + f"\n\n[Code mapping: {'; '.join(notes)}]"
    return query
