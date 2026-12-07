# Project V

Project V untersucht, wie sich vertikale Featurepartitionierung auf Modellqualität, Hyperparameter und Rechenaufwand auswirkt. Das Entwicklungsbeispiel trainiert eine zentrale logistische Regression und lokale Vergleichsmodelle für zwei Parteien auf denselben 80 künstlichen Beobachtungen.

**[Entwicklungsbeispiel ausführen](examples/development/README.md)** · **[Implementierungsplan und Abnahmestand](docs/IMPLEMENTIERUNGSPLAN.md)**

## Python-Umgebung

Die Standardumgebung für Project V liegt unter `.venv` im Projektverzeichnis und verwendet Python 3.11. Unter Windows lässt sich der Interpreter direkt aufrufen.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m project_v catalog
```

Wenn VS Code bereits einen anderen Interpreter gespeichert hat, wähle über **Python: Select Interpreter** die Datei `.venv/Scripts/python.exe`.

## Datensatz und Training auswählen

Die Befehle laufen im Projektverzeichnis. `catalog` zeigt die verfügbaren Datenverträge und Trainingsarme. `--dry-run` zeigt die aufgelösten Einstellungen und Lauf-IDs vor dem Start.

```powershell
python -m project_v catalog
python -m project_v train --dataset breast-cancer-wisconsin
python -m project_v train --dataset breast-cancer-wisconsin --family random_forest
python -m project_v train --dataset telco-customer-churn --arm central --arm vertical_hpo --partition-unit encoded_column --partition-unit raw_feature_group --C 0.1 1 --dry-run
```

Ohne `--dry-run` speichert `train` das Manifest unter dem gewählten Ausgabeordner und führt die Aufträge aus. `--resume` verwendet verifizierte Versuche desselben Manifests erneut. Daten kommen standardmäßig aus `Data/`. Über `--data-root` lässt sich für die Katalogauswahl ein anderes gemeinsames Datenverzeichnis angeben. Mit `--profile` liest derselbe Befehl ein gespeichertes Profil. In diesem Modus bezeichnet `--data-root` den direkten Ordner der CSV-Datei.

```powershell
python -m project_v train --profile profiles/pilot.toml --data-root Data/BreastCancerWisconsin --resume
```

Die Vorverarbeitung kann im Datenvertrag unter `[dataset.preprocessing]` definiert werden. Geeignete Katalogvorgaben lassen sich bei der Auswahl mit `--numeric-imputation`, `--categorical-imputation`, `--scaling` und `--encoding` ändern. Ordinalkodierung setzt für jede kategorische Spalte eine gespeicherte Reihenfolge voraus. Die Voreinstellungen werden je innerem Fold und im finalen Fit neu aus den jeweiligen Fitdaten gelernt. Bei einem Replay mit Rohdaten benötigt jede Partei die Rohmerkmale, aus denen ihre Ausgabespalten abgeleitet werden. Bei `encoded_column` können mehrere lokale Projektionen vom selben Rohmerkmal abhängen. Die Eigentümerschaft im Partitionsmanifest bezieht sich in diesem Fall auf die erzeugten Spalten.

Für partitionierte Läufe wählt `--strategy` das Verfahren und `--information-distribution` das Ziel. `SEMANTIC` benötigt Metadaten wie die Merkmalsgruppen im Telco-Vertrag. `--target-weights 0.7 0.3` setzt für zwei Parteien explizite Zielgewichte.

```powershell
python -m project_v train --dataset telco-customer-churn --arm vertical_plaintext --strategy SEMANTIC
python -m project_v train --dataset telco-customer-churn --arm vertical_hpo --strategy HYBRID_OPTIMIZATION --information-distribution CONCENTRATED --C 0.1 1
```

Die zentralen Familien neben der logistischen Regression nehmen feste Parameter aus `[trainer.parameters]` im gespeicherten Profil an. Für XGBoost wird die optionale Abhängigkeit `project-v[xgboost]` benötigt. Die vom Katalog ausgegebenen Arme geben den implementierten Trainingsumfang der jeweiligen Familie an.

Für XGBoost, lineare SVM, Random Forest, neuronale Netze, Gaussian Naive Bayes und kNN startet `party_local` lokale Fits mit festen Modellparametern und speichert die verfügbaren Ensemble-Regeln in `fusion.json`. `label_holder_local` liefert die Referenz des Labelhalters.

```powershell
python -m project_v train --dataset breast-cancer-wisconsin --family xgboost --arm central --arm label_holder_local --arm party_local
```

Mit `--search` sucht jede gewählte Trainingsvariante auf denselben inneren Folds und mit derselben Kandidatenliste nach ihren eigenen Parametern.

```powershell
python -m project_v train --dataset breast-cancer-wisconsin --family xgboost --arm central --arm label_holder_local --arm party_local --search
```

Ein gespeichertes Profil kann eine eigene geordnete Kandidatenliste vorgeben. Jeder Eintrag überschreibt die betreffenden Werte aus `[trainer.parameters]` und den Modellvorgaben.

```toml
[trainer]
family = "xgboost"
arms = ["central", "label_holder_local", "party_local"]
parameters = { n_estimators = 100 }
candidates = [{ max_depth = 3 }, { max_depth = 6 }, { max_depth = 9 }]
```

`candidates.json` dokumentiert die Fold-Ergebnisse. `winner.json` enthält die Parameter des anschließenden Fits. Bei `party_local` zählt der mittlere Macro-F1 der Parteien pro Fold. Nach diesem Fit werden die Ensemble-Regeln auf separaten Selektionsdaten bestimmt.

## Gemeinsames vertikales Training in Klartext

Die lineare SVM, Random Forest, das neuronale Netz (MLP), Gaussian Naive Bayes und kNN unterstützen `vertical_plaintext` mit festen Parametern sowie `vertical_transfer` und `vertical_hpo`. Transfer und HPO verwenden dieselbe Kandidatenliste und dieselben inneren Folds wie die automatisch eingeplante zentrale Suche. Der Transfer übernimmt deren Gewinner. Die vertikale HPO wählt ihren eigenen Gewinner nach Macro-F1. Für einen Vergleich innerhalb derselben Implementierung ist auch ein Kontrolllauf mit `--parties 1` möglich.

```powershell
python -m project_v train --dataset breast-cancer-wisconsin --family random_forest --arm vertical_transfer --arm vertical_hpo --strategy CORRELATION_GROUPING --parties 3 --label-holder 1 --n-estimators 9
```

Alle fünf Verfahren laufen im selben Prozess. Der Benchmark hat Zugriff auf die Merkmalsblöcke und die Labels. Das Partitionsmanifest hält den vorgesehenen Labelhalter fest. Die Simulation setzt bereits zugeordnete Sample-IDs voraus. Sie bietet keine kryptografische Isolation und misst keine Netzwerkkommunikation.

| Modell | Gemeinsame Rechnung | Vergleich zur zentralen Referenz |
|---|---|---|
| Lineare SVM | Die Parteien liefern Teilmargen und Gradienten für die gemeinsame Squared-Hinge-Optimierung. Die Scores werden über drei Kalibrierungsfolds bestimmt. | Gleiche Zielfunktion mit regularisiertem Intercept. Die Optimierung und Kalibrierung sind separat implementiert. |
| Random Forest | Pro Knoten werden Gini-Splitkandidaten über alle teilnehmenden Spalten verglichen. Der Baum folgt anschließend dem Split der Gewinnerpartei. | Die Simulation nutzt eigene Bootstrap- und Split-Zufallsfolgen und aggregiert harte Blattstimmen. Die scikit-learn-Referenz mittelt Blattwahrscheinlichkeiten. |
| MLP | Lokale lineare Projektionen werden vor der gemeinsamen ReLU-Schicht addiert. Das gemeinsame Fehlersignal bestimmt den Gradienten jedes Merkmalsblocks. | Gleiche Dense-Architektur und L2-Skalierung. Numerische Unterschiede können die Optimierungspfade verändern. |
| Gaussian Naive Bayes | Die Blöcke schätzen klassenweise Mittelwerte und Varianzen. Die Vorhersage addiert ihre Log-Likelihoods und den Klassenprior einmal. | Eine gemeinsame Varianzglättung verwendet die größte Merkmalsvarianz aus allen Fitblöcken. |
| kNN | Lokale Beiträge zur Minkowski-Distanz werden je Fit-ID addiert. Erst danach werden die global nächsten Nachbarn gewählt. | Batchweise exakte Suche ohne Indexaufbau. Bei gleicher Distanz gilt die gespeicherte Fit-Reihenfolge. |

Ein gemeinsames Beispiel sind vier bereits zugeordnete E-Mails mit den Merkmalswerten `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)` und den Labels regulär, Spam, Spam, regulär. Zentral stehen beide Merkmale in derselben Tabelle. Vertikal hält A das erste Merkmal und die Labels, B hält das zweite Merkmal. Für eine neue Mail `(0,1)` verwenden die Varianten dieselben Beobachtungen:

- **SVM.** Wenn A zur Marge 0 und B 0,6 beiträgt, ergibt sich bei Bias 0 die Marge 0,6. Erst die gemeinsame Marge geht in die Kalibrierung ein. Das lineare Modell kann das vollständige XOR-Muster nicht trennen.
- **Random Forest.** Ein Baum kann zuerst an A bei 0,5 und im linken Kind an B bei 0,5 teilen. Die Mail gelangt so zum Spam-Blatt. Das Blatt gibt eine Stimme ab, und der Wald zählt die Stimmen aller Bäume.
- **MLP.** Liefern A und B beispielhaft 0 und 0,6 zu einem gemeinsamen Neuron, ergibt sich bei Bias 0 nach ReLU die Aktivierung 0,6. Die Ausgabeschicht wandelt die Aktivierungen in Klassenscores um.
- **Naive Bayes.** Beide Merkmale haben in beiden Klassen denselben Mittelwert 0,5 und dieselbe Varianz 0,25 vor Glättung. Die summierten Log-Likelihoods und die gleichen Priors ergeben einen Gleichstand.
- **kNN.** Die quadrierten Teildistanzen zur gespeicherten Spam-Mail `(0,1)` sind bei A und B jeweils 0. Die Gesamtdistanz ist 0 und bei `k=1` gewinnt Spam.

## Versuche mit mehreren Partitionen planen

Ein gespeichertes Profil kann anstelle von `[partition]` eine `[partition_matrix]` enthalten. Pro Profil legst du einen Datenvertrag und eine Modellfamilie fest. Die Matrix kombiniert ihre Achsen mit den Seeds und den gewählten Trainingsarmen. Pro Seed wird die zentrale Referenz einmal geplant.

```toml
[partition_matrix]
party_counts = [2, 3, 5]
strategies = ["RANDOM", "CORRELATION_GROUPING"]
information_distributions = ["UNCONTROLLED", "BALANCED"]
partition_units = ["encoded_column", "raw_feature_group"]
label_holder = 0
```

`plan` schreibt Ausschlussgründe unter `excluded_partitions` ins Manifest. `train --profile … --dry-run` zeigt sie direkt an. Du kannst mit `list` nach Strategie, Parteienzahl und Informationsziel filtern.

```powershell
python -m project_v plan --profile profiles/study.toml --out outputs/study.json
python -m project_v list --manifest outputs/study.json --strategy CORRELATION_GROUPING --parties 3
```

Läufe mit denselben Ausgabewurzeln können berechnete Fitstatistiken über Prozesse hinweg wiederverwenden. Die Wiederverwendung setzt denselben Datenvertrag, dieselbe Code- und Softwareumgebung, geordnete Fit-IDs, Spalten und Statistikparameter einschließlich Seed voraus. Ein Cache-Treffer wird in den Partitionsmetriken protokolliert.

`collect` fasst verschiedene Partitionskonfigurationen mit derselben tatsächlichen Zuordnung unter `equivalent_partitions` zusammen. Eine Gruppe enthält die zugehörigen Lauf-IDs und einen Repräsentanten für die Partitionsauswertung. Die Zuordnung der Spalten zu Parteien, der Labelhalter, die Datensplits und bei der Suche auch die inneren Fold-Zuordnungen müssen übereinstimmen. Ergebnisse und Kosten bleiben pro Lauf nachvollziehbar.

Bei lokalen Modellen kann die Hyperparametersuche erfolgreiche Kandidatenbewertungen aus demselben Ausgabeordner wiederverwenden. Die Wiederverwendung verlangt denselben Datenvertrag, dieselbe Code- und Softwareumgebung, dieselben geordneten Fit- und Validierungszeilen, dieselben vorbereiteten Spalten und dieselbe Modellkonfiguration einschließlich Seed. `candidates.json` kennzeichnet wiederverwendete Bewertungen. Die finalen lokalen Modelle werden über den vorhandenen Modellcache wiederverwendet. Der Benchmarkbericht zählt neue und wiederverwendete Kandidatenbewertungen getrennt. Für eine Messung mit leerem Cache verwende einen neuen Ausgabeordner.

`partition.json` enthält für die finale Partitionierung die residenten Bytes des Prozesses zu Beginn und die höchste gemessene Belegung während der Phase. `partition_memory_bytes` gibt deren Differenz an. Die Stichproben erfolgen etwa alle 10 ms sowie am Anfang und Ende. Sehr kurze Speicherpeaks können zwischen Stichproben liegen. Die Messung beginnt nach dem Vorverarbeitungsfit und erfasst die Zuordnung samt Diagnostik.

## SecureBoost mit FATE

Der Arm `secureboost` verwendet FATE Hetero SecureBoost im Standalone-Modus für binäre Klassifikation mit zwei Parteien und festen Modellparametern. `pyfate==2.2.0` benötigt ältere NumPy- und scikit-learn-Versionen. Für eine Neuinstallation ist eine separate Python-3.11-Umgebung mit Pandas 2 vorgesehen. Wenn `pyfate` bereits in der aktiven Projektumgebung installiert ist, verwendet der Adapter deren Interpreter automatisch. Ein Probelauf mit `--dry-run` zeigt die Konfiguration auch ohne FATE.

```powershell
.\.venv\Scripts\python.exe -m venv .venv-fate
.\.venv-fate\Scripts\python.exe -m pip install -r requirements-fate.txt
$env:PROJECT_V_FATE_PYTHON = (Resolve-Path .\.venv-fate\Scripts\python.exe).Path
```

```powershell
python -m project_v train --dataset breast-cancer-wisconsin --family xgboost --arm central --arm secureboost --n-estimators 3 --max-depth 3
```

Beide Arme verwenden denselben Datensplit. FATE erhält die bereits ausgerichteten und vorverarbeiteten Merkmalsblöcke. Der Labelhalter übernimmt die Gastrolle und bekommt als einziger Worker die Trainingslabels. Der Benchmark startet die Worker auf demselben Rechner. Der übergeordnete Prozess hat Zugriff auf beide Blöcke und das gespeicherte Modellbündel enthält beide Rollenmodelle. Zeiten des FATE-Aufrufs werden im jeweiligen Fit- und Inferenzereignis gemessen. Kommunikationsbytes sind noch offen. XGBoost und FATE verwenden unterschiedliche Voreinstellungen für Baumdetails. Der Vergleich hält die explizit gesetzte Baumzahl, Tiefe und Lernrate gleich.

Am 02.12.2026 liefen Training und Testinferenz auf Wisconsin mit FATE 2.2.0 unter Windows und Python 3.11.9 durch. Der Lauf verwendete Seed 42, einen Baum und Maximaltiefe 2. Das in einem neuen Python-Prozess geladene Modell reproduzierte alle 114 Testvorhersagen. Der Lauf in der vorhandenen Umgebung mit Pandas 3.0.6 benötigte Anpassungen im Worker. FATE meldete beim Packen der Gradienten eine PyTorch-Warnung zu einem schreibgeschützten NumPy-Array. Die frische Umgebung aus `requirements-fate.txt` steht für einen eigenen Abnahmelauf noch aus.

Unter Windows verwendet der Worker eine interne FATE-Rechenpartition und öffnet LMDB-Datenbanken ausschließlich im Arbeitsverzeichnis des jeweiligen FATE-Aufrufs unter `fate-data`. Dieses Verzeichnis ist bei Projektläufen temporär. Der Worker begrenzt das LMDB-Mapping standardmäßig auf 8 MiB je Datenbank. Bei `MapFullError` kann `PROJECT_V_FATE_LMDB_MAP_BYTES` auf einen Wert zwischen 1 und 256 MiB in Bytes gesetzt werden. Die Laufzeitprüfung legt eine kleine LMDB-Datenbank an und kontrolliert ihre Dateigröße.

Ältere FATE-Standalone-Läufe können unter `.venv\Lib\data` noch Arbeitsdaten enthalten. Sobald diese Läufe beendet sind und ihre Arbeitsdaten entbehrlich sind, lässt sich vom Projektverzeichnis aus genau dieser Ordner entfernen.

```powershell
Remove-Item -LiteralPath .\.venv\Lib\data -Recurse -Force
```

Für den Vergleich mit erneuter Hyperparameteroptimierung stehen zwei weitere Arme bereit. Der Plan ergänzt automatisch eine zentrale XGBoost-Suche. `secureboost_transfer` übernimmt deren Gewinner. `secureboost_hpo` bewertet dieselbe Kandidatenliste selbst auf den gleichen inneren Folds. Der Benchmarkbericht vergleicht beide Arme mit der zentralen Referenz und weist die Differenz zwischen erneuter Suche und Transfer aus.

```powershell
python -m project_v train --dataset breast-cancer-wisconsin --family xgboost --arm secureboost_transfer --arm secureboost_hpo --n-estimators 3 --output outputs/secureboost-search
```

Der Katalog variiert in diesem Beispiel die Baumtiefe. Eigene Kandidaten lassen sich in einem TOML-Profil festlegen. Jede Kandidatenbewertung in SecureBoost startet FATE für Fit und Inferenz. Die Baumparameter haben in XGBoost und FATE die gleiche beabsichtigte Bedeutung. Weitere Backendvorgaben können das gelernte Modell beeinflussen.

## Benchmarkbericht erstellen

`benchmark-report` verifiziert die Läufe eines Manifests und vergleicht die Testqualität mit der passenden zentralen Referenz. Für die verfügbaren Fusionsregeln lädt der Bericht die gespeicherten Modelle und wertet sie mit `--data-root` auf dem Testsplit aus. Der Datenpfad bezeichnet den direkten Ordner der CSV-Datei. Für Arme mit gespeicherten Testvorhersagen reicht das Laufverzeichnis. Ohne Datenpfad bleibt die Testqualität der Fusionsregeln als ausstehend gekennzeichnet.

```powershell
python -m project_v benchmark-report --manifest outputs/study.json --inputs outputs/study --out outputs/study/summary --data-root Data/BreastCancerWisconsin
```

Die Ausgabe enthält `Benchmarkbericht.md`, `benchmark_report.json` und `collection.json`. Differenzen werden pro Seed und über vollständige Paare hinweg berichtet. `report` bleibt der Befehl für den ursprünglichen LR-Pilotbericht. Fit und Inferenzzeiten stammen aus den Laufartefakten. Die Testinferenz einer Fusion wird auf dem Rechner gemessen, der den Bericht erstellt.

| Bereich | Inhalt |
|---|---|
| [examples/development/](examples/development/) | Anleitung, lauffähiges TOML-Profil und zugehörige CSV |
| [src/project_v/](src/project_v/) | CLI, Laufplanung, Datenzugriff, Training und Auswertung |
| [tests/](tests/) | Automatisierte Prüfungen für Datenvertrag, Splits, CLI und Modell-Replay |
| [docs/unterlagen/](docs/unterlagen/) | Datensatzkatalog, Partitionsverfahren und Beschreibung des vertikalen Modelltrainings |
| `outputs/` | Lokal erzeugte Manifeste, Splits, Modelle und Ergebnisse |

Für Änderungen am Ablauf ist [runner.py](src/project_v/runner.py) der Einstieg. Dort lässt sich ein Lauf vom Laden der Daten bis zum Speichern der Ergebnisse verfolgen. Der [Modelladapter](src/project_v/trainers/sklearn.py) enthält die scikit-learn-Pipeline für das Training und die Vorhersage.


### Ensemble-Selektion nach vertikalem Splitting

Bei einem gemeinsamen `party_local`-Lauf werden dieselben lokalen Modelle und
Selektionsscores für sämtliche Regeln wiederverwendet. Die drei ursprünglichen
Baselines bleiben unverändert. Neue Regeln verwenden (sofern nicht anders
angegeben) gleichgewichtete Klassenwahrscheinlichkeiten der ausgewählten Parteien.

| Regel in `fusion.json` | Auswahl beziehungsweise Fusion |
|---|---|
| `best_party` | Höchstes Einzelmodell-Macro-F1 |
| `equal_weights` | Alle Parteien gleichgewichtet |
| `learned_weights` | Nichtnegative Gewichte, Log-Loss-Minimum |
| `top_k` | Beste Präfixlänge der nach Einzel-F1 sortierten Parteien |
| `threshold` | Einzel-F1 mindestens 90 % des besten Einzel-F1 |
| `forward_selection` | Greedy hinzufügen bei strikter Ensemble-F1-Verbesserung |
| `backward_elimination` | Greedy entfernen, solange Ensemble-F1 nicht sinkt |
| `exhaustive_selection` | Alle nichtleeren Teilmengen bis einschließlich 10 Parteien |
| `diversity_selection` | Greedy: Ensemble-F1 plus 0,05 × mittleres paarweises Fehler-Disagreement |
| `stacking` | Logistische Regression auf den Klassenwahrscheinlichkeiten aller Parteien |
| `dynamic_selection` | Pro Fall beste obere Hälfte nach geglätteter klassenbedingter Präzision × Konfidenz, Zuverlässigkeitsgewichtung |
| `cost_aware` | Greedy: Ensemble-F1 minus 0,05 × Anteil benötigter Parteien |

Die beiden lernbasierten Fusionsvarianten (Stacking und dynamische Auswahl)
benötigen alle lokalen Scores; die dynamische Auswahl spart daher keine lokalen
Fits oder Score-Berechnungen. Die Kostenregel verwendet die Parteienzahl als
Proxy, keine gemessenen Kommunikations- oder Laufzeitkosten. Grenzen und
übersprungene Regeln werden in `skipped_rules` dokumentiert. Die Selektionsscores
der Regeln sind Anpassungswerte, insbesondere bei Stacking und Gewichtslernen,
keine unabhängigen Qualitätsnachweise. Testdaten bleiben ausschließlich der
Endauswertung vorbehalten.

`selected_rule` bezeichnet die Regel mit dem höchsten Selektions-Macro-F1,
bei Gleichstand mit weniger Mitgliedern, danach nach Regelnamen. Der Predictor
lässt sich mit `load_fusion_model(attempt)` laden; alternativ kann eine konkrete
Regel übergeben werden. Der Benchmarkbericht wertet alle tatsächlich
persistierten Regeln aus (auch ältere Bündel mit nur drei Regeln).
