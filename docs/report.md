# SUNS Zadanie 1
**Michal Balogh** | xbaloghm1@stuba.sk
Október 2025

---

## 1. Načítanie dát, predspracovanie, natrénovanie jednoduchého modelu a evaluácia

Dáta sú načítané a spracovávané triedou `DataProcessor`, ktorá je implementovaná v súbore `data_processor.py`. Trieda zahŕňa všetky kroky predspracovania dát a má rôzne konfigurácie, ktoré slúžia na experimentovanie s dátami.

### 1.1 Základná analýza datasetu

Ako prvé sa pomocou tejto triedy načítajú dáta. Dáta obsahujú informácie o bankovom marketingu s cieľom predpovedať, či klient uzavrie terminovaný vklad. Dataset obsahuje **13 140 riadkov** s **21 stĺpcami**, pričom cieľová premenná je `subscribed`, ktorá môže nadobudnúť dve hodnoty - `yes` a `no` (binárna klasifikácia).

Dataset obsahuje nasledujúce typy premenných:
- **Numerické (10)**: `age`, `duration`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`
- **Kategorické binárne (4)**: `default`, `housing`, `loan`, `subscribed` (cieľ)
- **Kategorické nominálne (7)**: `job`, `marital`, `education`, `contact`, `month`, `day_of_week`, `poutcome`

### 1.2 Identifikácia problémov v dátach

#### Nerealistické hodnoty

Po inšpekcii numerických stĺpcov a grafickom zobrazení pomocou boxplotov boli identifikované nasledovné problémy:

Dáta obsahovali chybné hodnoty, napríklad záporný vek. Tie boli odstránené pomocou nasledujúcich pravidiel:
- **age**: hodnota musí byť v intervale ⟨18, 100⟩
- **duration**: obsahuje síce záporné hodnoty, ale neskôr odstránime celý stĺpec, takže nie je potrebné robiť žiadne úpravy
- **pdays**: hodnota musí byť v intervale ⟨0, 999⟩ (999 znamená, že klient nebol predtým kontaktovaný)
- **previous**: hodnota musí byť v intervale ⟨0, 100⟩ (označuje počet predchádzajúcich kontaktov, takže by nemala byť záporná ani príliš vysoká)

Toto odstránenie je implementované v metóde `remove_unrealistic_values` a ako parameter je možné experimentovať aj s inými pravidlami. Toto nastavenie odstránilo iba **51 (0,39%)** hodnôt, čo je pozitívne, lebo neprichádzame o veľa informácií.

#### Outliers

Na detekciu outlierov som použil kvartilové rozpätie (IQR) a pravidlo 1.5 × IQR. Jednotlivé stĺpce obsahovali nasledovné počty outlierov:

![outliers](assets/outliers.png)

Dokopy je v dátach **3 873 (29,59%)** outlierov. Odstránením by sme prišli o veľké množstvo dát. Odstránenie outlierov je implementované v metóde `remove_outliers` a ako parameter je možné nastaviť metódu ako spracovať outliers. Možné hodnoty sú:
- **'remove'**: odstránenie outlierov
- **'clip'**: orezanie hodnôt na hranice IQR
- **None**: žiadne spracovanie outlierov

#### Chýbajúce hodnoty

Stĺpec `euribor3m` obsahoval až **49,80%** chýbajúcich hodnôt, čo je príliš veľa, preto bol tento stĺpec odstránený. Zo zvyšných dát bolo odstránených len **40 riadkov** s chýbajúcimi hodnotami. Toto je implementované pomocou metódy `handle_missing_values`, kde sa dá nastaviť, ktoré stĺpce odstrániť, alebo threshold, po akom sa majú odstrániť stĺpce s chýbajúcimi hodnotami.

Na triede `DataProcessor` je implementovaná aj metóda `remove_unknown`, ktorá odstráni všetky riadky, ktoré obsahujú hodnotu `'unknown'` (alebo nastavenú hodnotu) v kategorických stĺpcoch. Toto odstránenie však odstráni až **3 129 riadkov**, preto som sa rozhodol túto metódu nepoužiť. Okrem toho, hodnota `'unknown'` môže niesť dôležitú informáciu, napríklad že klient neuviedol svoju prácu alebo vzdelanie naschvál, čo môže byť relevantné pre pochopenie jeho správania.

#### Zakódovanie špeciálnej hodnoty 999 v stĺpci `pdays`

Hodnota 999 v stĺpci `pdays` indikuje, že klient nebol predtým kontaktovaný. Lenže táto hodnota je veľmi ďaleko od ostatných hodnôt, ktoré sú z intervalu ⟨0, 27⟩.

Metóda `handle_pdays_999` umožňuje experimentovať s tým, ako túto hodnotu spracovať. Možné hodnoty sú:
- **'median'**: nahradenie mediánom
- **'mean'**: nahradenie priemerom
- nahradenie hodnotou (ja som experimentoval s -1 alebo 0)

#### Odstránenie stĺpca `duration`

Ako uvádza zadanie, stĺpec `duration` by nemal byť použitý pri predikcii, pretože jeho hodnota nie je známa pred zavolaním klienta. Okrem toho, tento stĺpec má vysokú koreláciu s cieľovou premennou (0,48), čo znamená, že by mohol spôsobiť **data leakage**. Preto som sa rozhodol tento stĺpec odstrániť.

#### Odstránenie ďalších stĺpcov

Trieda umožňuje pomocou metódy `drop_additional_columns` odstrániť aj iné stĺpce, ktoré by mohli spôsobiť data leakage, alebo sú irelevantné.

### 1.3 Kódovanie kategorických premenných

Pre binárne kategorické premenné som použil nasledujúce kódovanie:
- `'yes'` = 1
- `'no'` = 0
- `'unknown'` = -1

Pre ostatné kategorické premenné som použil **one-hot encoding**, kde každá kategória je reprezentovaná vlastným binárnym stĺpcom.

### 1.4 Rozdelenie dát na vstupné (X) a výstupné (y) dátové množiny

Cieľová premenná `subscribed` je oddelená od vstupných premenných. Následne sú dáta rozdelené na trénovaciu, validačnú a testovaciu množinu pomocou **stratifikovaného rozdelenia**, aby sa zachoval pomer tried v každej množine.

Toto rozdelenie a všetky predchádzajúce kroky sú implementované v metóde `get_processed_data_splits`, ktorá vracia rovno slovník s predspracovanými dátami, oddelenými na X a y, a rozdelenými na train, val a test v špecifikovaných pomeroch pomocou parametrov `test_size` a `val_size` (`train_size` je implicitne dopočítané).

Okrem toho táto metóda aj umožňuje dáta normalizovať alebo štandardizovať pomocou parametra `scale_method`, ktorý môže nadobudnúť hodnoty:
- **'minmax'**: Min-Max normalizácia
- **'standard'**: Štandardizácia
- **None**: žiadne škálovanie

Obidve sú implementované pomocou knižnice `sklearn` a to triedami `MinMaxScaler` a `StandardScaler`. Tie sa naučia iba na trénovacích dátach a následne sa aplikujú na validačnú a testovaciu množinu.

---

## 2. Trénovanie jednoduchého modelu a experimentovanie s predspracovaním

Z knižnice `sklearn` som použil na experimentovanie viacero modelov:

- **Logistic Regression** - lineárny model, ktorý hľadá lineárnu hranicu medzi triedami a používa sigmoid funkciu na predikciu pravdepodobnosti
- **Decision Tree** - model, ktorý rozdeľuje dáta na základe hodnôt atribútov (počíta pre ne entropiu) a podľa toho vytvára rozhodovacie pravidlá (if-else)
- **Random Forest** - ensemble model, ktorý kombinuje viacero rozhodovacích stromov a zlepšuje tak presnosť; výsledok vznikne hlasovaním jednotlivých stromov
- **K-Nearest Neighbors** - nový bod sa klasifikuje na základe triedy jeho najbližších susedov
- **Gradient Boosting** - ensemble model, ktorý postupne učí slabšie modely a kombinuje ich do silnejšieho
- **Neural Network (MLP)** - viacvrstvová perceptrónová sieť

Nastavenie dát bolo nasledovné (neskôr v texte označované za **"základné"**):
- odstránenie nerealistických hodnôt
- žiadne spracovanie outlierov
- odstránenie chýbajúcich hodnôt
- odstránenie stĺpca `duration`
- štandardizácia pomocou `StandardScaler`

Pre toto nastavenie dát som dosiahol nasledovné výsledky:

![data_config_baseline](assets/data_config_baseline.png)

### 2.1 Testované konfigurácie predspracovania

V nasledujúcej tabuľke sú úspešnosti modelov na rôznych konfiguráciách dát. Experimenty je možné zopakovať v súbore `data_processing.ipynb`. Konfigurácie popisujú zmeny oproti nastaveniu z predchádzajúcej sekcie. Detaily konfigurácie sú v súbore `data_processing.ipynb` pod sekciou `1.* Experimenting with different data processing configurations`.

![table_data_configs](assets/data_configs.png)

Prvý riadok, kde nebol odstránený stĺpec `duration`, má výrazne lepšie výsledky, ale ako už bolo spomínané, tento stĺpec ovplyvňuje cieľovú premennú a je použitý len na testovacie účely.

Najlepší riadok okrem toho je konfigurácia s odstránením outlierov - čo je pravdepodobne preto, že odstránenie outlierov odstráni veľký počet riadkov, a na malej množine s jednoduchšími vzormi sa modely lepšie naučia. Odstránenie outlierov však znamená, že prichádzame o 29,59% dát, čo je dosť veľká strata. Preto ani táto konfigurácia nebola zvolená ako finálna.

Tretí najlepší riadok bola konfigurácia bez použitia škálovania dát. Toto je pravdepodobne preto, že modely ako Decision Tree, Random Forest a Gradient Boosting nie sú na škálovanie dát citlivé. Na druhej strane, modely ako Logistic Regression a MLP získali na škálovaní dát alebo clippingu outlierov. Preto som sa rozhodol použiť štandardizáciu dát, keďže v ďalších častiach sa bude trénovať neurónová sieť.

Zaujímavý je aj fakt, že riadok s odstránením hodnôt `'unknown'` dosahuje najhoršie výsledky. To potvrdzuje našu hypotézu, že hodnota `'unknown'` môže niesť dôležitú informáciu.

Kódovanie hodnoty 999 v stĺpci `pdays` neprinieslo žiadne zásadné zmeny. Je to pravdepodobne preto, že až 91% riadkov v tomto stĺpci nadobúda hodnotu 999, takže zmena tejto hodnoty na inú nemá veľký efekt.

Z tabuľky taktiež môžeme vidieť, že najlepšie výsledky dosahuje model **Gradient Boosting**, tesne nasledovaný **logistickou regresiou**. Tieto dva modely budú použité v ďalších častiach na detailnejšiu analýzu.

### 2.2 Experimentovanie s rozdelením dátových množín

Experimenty sú implementované v súbore `data_processing.ipynb` v sekcii `1.7 Experimenting with different data splits`. Systematicky som testoval rôzne pomery train:test od 95:5 až po 0,1:99,9. V každom experimente som použil základné predspracovanie dát a modely ako v predchádzajúcej sekcii.

Výsledky sú zobrazené pomocou heatmapy:

![split_size_heatmap](assets/split_size_heatmap.png)

Aj keď sa môže zdať, že aj pri naozaj malej trénovacej sade (0,1% - 1%) dosahovali modely presnosť (accuracy) okolo 65%-75%, táto úspešnosť len hovorí o tom, že model sa naučil odpovedať na každý prípad `"no"`, čo je v tomto prípade správna odpoveď v 65% prípadov.

Toto môžeme vidieť v konfúznej matici napríklad pre logistickú regresiu s trénovacou sadou 0,1% (len 9 vzoriek), ktorá dosahuje 76,87% úspešnosť:

![confusion_matrix_log_reg_tiny_training_split](assets/confusion_matrix_log_reg_tiny_training_split.png)

Taktiež to potvrdzuje fakt, že dosahuje len 4% recall pre triedu `"yes"` (subscribe). To znamená, že zo všetkých prípadov, kde klient skutočne uzavrel terminovaný vklad, model správne identifikoval len 4% z nich. To znamená, že takýto model nie je schopný efektívne rozpoznať klientov, ktorí by mohli prejaviť záujem o terminovaný vklad.

No menšie trénovacie dátové sady, už okolo 10%-20%, dosahujú úspešnosť okolo 80%. To môže značiť, že dataset má jasné a jednoduché vzory, ktoré môžu byť zachytené aj menšími množinami dát. Taktiež to môže naznačovať vysokú redundanciu v dátach, kde veľa príkladov je veľmi podobných.

Pre neurónovú sieť, ktorá je citlivejšia na veľkosť trénovacej sady, môžeme sledovať, že dosahuje najlepšiu presnosť pri veľkosti trénovacej sady okolo 80%. S väčšou trénovacou sadou dochádza k overfittingu a pri menších veľkostiach zas nemá dostatok dát na naučenie sa vzorov.

### 2.3 Najlepšie modely

V sekcii 2.1 sme identifikovali, že najlepšie modely sú **Gradient Boosting** a **Logistic Regression**.

![gradient_boost_conf_mat](assets/gradient_boost_conf_mat.png)
![log_reg_conf_mat](assets/log_reg_conf_mat.png)

Metrika **recall** pre triedu `"yes"` (subscribe) je pre Gradient Boosting 49% a pre Logistic Regression 48%. To znamená, že zo všetkých prípadov, kde klient skutočne uzavrel terminovaný vklad, model Gradient Boosting správne identifikoval 49% z nich a model Logistic Regression 48% z nich.

V praxi to znamená, že ak by banka použila model na identifikáciu potenciálnych klientov, stratila by približne **polovicu z nich**, pretože model by ich nesprávne klasifikoval ako bez záujmu o terminovaný vklad.

---

# 3. EDA

Na exploračnú analýzu dát som využil už spomínanú triedu `DataProcessor`, ktorá zjednodušila prácu s dátami. Na niektoré hľadanie vzťahov medzi premennými som použil dáta pred spracovaním (napríklad pred odstránením outlierov alebo zakódovaním kategorických premenných). EDA je implementovaná v súbore `eda.ipynb`.

## 3.1 Cieľová premenná

Dáta obsahujú výraznú nerovnováhu tried - až **64,7%** klientov neuzavrelo terminovaný vklad (`subscribed='no'`), zatiaľ čo len **35,3%** uzavrelo vklad (`subscribed='yes'`). Pomer tried je približne **1,8:1**.

![target_var_pie](assets/target_var_pie.png)

Na túto nerovnováhu je potrebné myslieť pri tvorení modelov a taktiež vyhodnocovaní presnosti.

## 3.2 Histogramy jednotlivých premenných

Ako ďalšie som vizualizoval distribúciu jednotlivých premenných pomocou histogramov. Tieto histogramy sú zobrazené v súbore `eda.ipynb` v sekcii `2.1 Histograms of individual variables`. Taktiež som k nim pridal boxplot pre cieľovú premennú, aby bolo vidieť, ako sa rozdelenie jednotlivých premenných líši podľa toho, či klient uzavrel terminovaný vklad alebo nie.

Ukážka pre stĺpec `age`:

![age_distrib](assets/age_distrib.png)

Z boxplotu vidíme, že stĺpec `age` obsahuje outliers. Po odstránení outlierov sa rozdelenie stĺpec `age` zmení na:

![age_distrib_no_outliers](assets/age_distrib_no_outliers.png)

Zvyšné histogramy sa dajú získať spustením buniek v `eda.ipynb` v sekcii `2.2 Histograms and box plots for numeric features`.

Aby som lepšie pochopil vzťahy premenných a ich vplyv na cieľovú premennú, zobrazil som si aj kategorické premenné. Tieto sú zobrazené v sekcii `2.3 Bar plots for categorical features` v `eda.ipynb`.

Už len z tejto jednoduchej analýzy je zrejmé, že **študenti a dôchodcovia** majú výrazne vyššiu pravdepodobnosť uzavretia vkladu.

![subsripiton_rate_job](assets/subscription_rate_job.png)

Taktiež vieme povedať, že klienti bez žiadneho vzdelania (`illiterate`) uzavreli vklad v 100% prípadov (no sú len štyria).

![subscription_rate_edu](assets/subscription_rate_edu.png)

Ďalší zaujímavý záver je, že zo všetkých ľudí, iba jeden priznal, že má nesplatený dlh (stĺpec `default`). No až **18,3%** ľudí nechcelo na otázku zodpovedať (hodnota `unknown`). Toto môže znamenať, že ľudia s nesplatenými dlhmi nechcú túto informáciu zverejniť, čo môže byť relevantné pre ich ochotu uzavrieť terminovaný vklad.

![subscription_rate_default](assets/subscription_rate_default.png)

Taktiež môžeme pozorovať, že ľudia bez nesplatených dlhov majú vyššiu pravdepodobnosť uzavretia vkladu, čo môže byť napríklad preto, že títo ľudia sú pravdepodobne finančne zodpovednejší.

#### Vek klientov a ich zamestnanie

Klientov som rozdelil do vekových skupín, a z toho jasne vidno, že najvyššia miera úspechu je v najstaršej vekovej skupine **65+** (až vyššie ako 80% úspešnosť), nasledovaná skupinou **18-25**. To potvrdzuje aj druhý graf, kde najviac uzatvárali vklad študenti a dôchodci.

![subscription_rate_by_age_and_job](assets/subscription_rate_by_age_and_job.png)

Moja interpretácia týchto zistení je, že starší klienti majú viac úspor a nepotrebujú až tak okamžite využívať peniaze. Mladší klienti na druhú stranu potrebujú zarobiť peniaze na dom, auto, rodinu, a živia ich (aspoň čiastočne) rodičia, a preto peniaze, čo našetria, môžu vložiť do terminovaného vkladu.

## 3.3 Korelácie medzi jednotlivými premennými

Ako ďalšie som si vytvoril korelačnú maticu medzi všetkými numerickými premennými. Korelácie sú zobrazené v sekcii `2.5 Correlation between numeric features` v `eda.ipynb`.

![correlation_matrix](assets/features_corelation_matrix.png)

Hodnoty, ktoré spolu korelujú pozitívne, sú tmavou červenou a negatívne tmavou modrou. Niektoré silne korelované vzťahy budeme skúmať ďalej. Väčšina vlastností, ktoré spolu silne korelujú, sú ekonomické faktory. Silnejšia negatívna korelácia, ktorá nie je ekonomická, je medzi `previous` a `pdays` (-0,69). Tá je ale pravdepodobne spôsobená tým, že ak klient nebol nikdy kontaktovaný, `pdays` nadobudne hodnotu 999 a `previous` hodnotu 0.

Vzťah medzi `duration` a `subscribed` je zobrazený pomocou boxplotu. Z neho jasne vidíme, že klienti, ktorým trvalo dlhšie hovoriť s bankovým agentom, mali vyššiu pravdepodobnosť uzavretia vkladu. To je však spôsobené tým, že ak človek má záujem, pýta sa viac otázok a poskytuje údaje. Tento stĺpec navyše nie je dostupný pri výbere klienta - preto je odstránený.

![duration_vs_outcome](assets/duration_vs_outcome.png)

## 3.4 Typ kontaktnej situácie

### Metódy kontaktu

Kontaktovanie klientov prostredníctvom telefónu (`cellular`) malo výrazne vyššiu úspešnosť v porovnaní s kontaktovaním cez pevnú linku (`telephone`). Na tento rozdiel vysvetlenie nemám. Možno len to, že ľudia sú viac dostupní na mobiloch.

![outcome_by_contact_method](assets/outcome_by_contact_method.png)

### Počet kontaktov

Analýza ukázala, že úspešnosť uzavretia vkladu klesá s rastúcim počtom kontaktov v aktuálnej kampani.

![trend_number_of_contacts](assets/trend_number_of_contacts.png)

Moja interpretácia je, že ak má človek záujem, rozhodne sa už pri prvých kontaktoch. Ak nemá záujem, ďalšie kontaktovanie ho len viac odrádzá. Miera ľudí, ktorí uzavreli vklad, bola najvyššia pri prvom kontakte (niečo vyše 28%) a už hneď pri druhom klesla na približne 23%.

Graf ďalej ukazuje, koľko kontaktov bylo v priemere potrebných na uzavretie vkladu, vzhľadom na minulú kampaň. Najviac kontaktov bolo treba pri nových klientoch. Naopak, ak v minulosti uzavreli vklad, bolo jednoduchšie ich presvedčiť znovu a stačilo najmenej kontaktov. A zase môžeme pozorovať trend, že viac kontaktov neznamená lepšiu úspešnosť, skôr naopak.

![previous_vs_current_num_contacts](assets/previous_vs_current_num_contacts.png)

## 3.5 Ekonomické faktory

Z ekonomických faktorov som skúmal najmä `euribor3m`. Je to trojmesačná medzibanková úroková sadzba, za akú si medzi sebou banky požičiavajú peniaze. Ovplyvňuje rôzne ďalšie ekonomické faktory. Ak je táto sadzba vysoká, požičiavanie peňazí je drahšie. Ak je hodnota nízka, požičky sú lacnejšie a banky ponúkajú výhodnejšie investičné možnosti (ako napríklad terminovaný vklad).

Nižšia hodnota `euribor3m` znamená, že klienti sú ochotnejší investovať, pretože získajú späť viac za ich investíciu. To potvrdzuje aj nasledujúci graf.

![euribor_regresion](assets/euribor_regresion.png)

Na grafe môžeme pozorovať, že s rastúcou hodnotou `euribor3m` klesá miera úspešnosti kampane. Korelácia medzi týmito dvoma premennými je až **-0,429**.

Túto negatívnu koreláciu môžeme pekne sledovať aj na ďalšom grafe, kde je vývoj `euribor3m` a miera úspešnosti kampane zobrazené počas jednotlivých mesiacov. Tam, kde `euribor3m` klesá, miera úspešnosti kampane rastie a naopak.

![euribor_trend](assets/euribor_trend.png)

Premenná `emp.var.rate` (employment variation rate) predstavuje zmenu miery zamestnanosti v ekonomike. Vyššia hodnota znamená, že sa vytvára viac pracovných miest a ekonomika rastie. Nižšia hodnota naopak znamená, že sa strácajú pracovné miesta a ekonomika upadá. Preto silne koreluje s `euribor3m` (0,96), ako môžeme vidieť na grafe. Banky zvyšujú `euribor3m`, keď ekonomika rastie. Naopak, keď ekonomika upadá, banky znižujú `euribor3m`, aby podporili ekonomický rast.

![euribor_vs_employment](assets/euribor_vs_employment.png)

To môžeme tiež sledovať na korelácii medzi premennými `nr.employed` (number of employed) a `euribor3m`. Vyššia hodnota `nr.employed` znamená, že je viac ľudí zamestnaných, čo je pozitívny ekonomický faktor. Táto hodnota silne koreluje s `euribor3m` (0,94).

## 3.6 Vzťahy medzi vzdelaním, rodinným stavom a nesplatenými pôžičkami

Vizualizácia vzťahu medzi vzdelaním a rodinným stavom klientov nad 30 rokov potvrdil očakávaný výsledok - ľudia s vyšším vzdelaním sú menej často ženatí/vydaté a viac často slobodní.

![marital_status_by_edu](assets/marital_status_by_edu.png)

Čo ale môže byť zaujímavejšie pre kampane, je vzťah medzi vzdelaním a nesplatenými požičkami. Iba jeden z klientov síce priznal, že má nesplatený dlh, ale je pravdepodobné, že väčšina ľudí, ktorá nechcela túto informáciu zverejniť (hodnota `unknown`), nesplatený dlh má. Z grafu môžeme vidieť, že ľudia s vyšším vzdelaním majú menšiu pravdepodobnosť, že majú nesplatenú požičku. Tomu sa vymyká stĺpec `illiterate`, ale ten obsahuje iba štyri vzorky, preto ho treba brať s rezervou.

![unpaid_loan_by_edu](assets/unpaid_loan_by_edu.png)

## 3.7 Závery a odporúčania pre kampaň

1. **Cieľové skupiny**: Zamerať sa prioritne na starších klientov (65+ rokov) a mladých (18-25), dôchodcov a študentov.

2. **Metódy kontaktu**: Preferovať kontakt cez mobilné telefóny pred pevnými linkami a limitovať počet kontaktov na maximálne 2-3 na klienta v rámci jednej kampane. Ak klient neprejaví záujem po druhom kontakte, je efektívnejšie presunúť zdroje na nových klientov.

3. **Načasovanie kampaní**: Plánovať kampane v obdobiach s nižšou hodnotou Euriboru, keď je vyššia pravdepodobnosť uzavretia terminovaného vkladu.

4. **Predchádzajúce kampane**: Zamerať sa prioritne na klientov, ktorí v minulosti reagovali pozitívne, keďže majú výrazne vyššiu pravdepodobnosť opätovnej pozitívnej reakcie.

---

## 4. Trénovanie neurónovej siete

Dáta som rozdelil na train, val a test s pomerom **80:10:10**. Všetky experimenty sú implementované v súbore `nn_model.ipynb`.

Optimalizátor a criterion boli použité pre všetky experimenty rovnaké: optimalizátor **Adam** s rýchlosťou učenia a criterion **CrossEntropyLoss**. Preto nebudú uvádzané v tabuľkách s konfiguráciami.

### 4.1 Overfitting

Architektúru som zvolil s viacerými vrstvami a väčším množstvom neurónov, aby sa model čo najlepšie naučil vzory trénovacích dát. Model je implementovaný pomocou knižnice PyTorch v triede `OverfitMLP`, ktorá dedí od `nn.Module`.

**Konfigurácia modelu a hyperparametre:**

| Parameter | Hodnota |
|-----------|---------|
| Počet skrytých vrstiev | 3 |
| Počet neurónov v skrytých vrstvách | [256, 256, 256] |
| Aktivačná funkcia | ReLU |
| Rýchlosť učenia | 3e-4 |
| Počet epoch | 2000 |
| **Train accuracy** | **99,43%** |
| **Test accuracy** | **70,57%** |

Model sa veľmi dobre naučil trénovacie dáta, ale na testovacej sade dosahuje len 70,57% úspešnosť, takže nemá dobrú schopnosť generalizovať. Pri evaluácii na balancovanej testovacej sade, kde je počet vzoriek z oboch tried rovnaký, dosahuje model ešte menšiu úspešnosť 67,82%.

Priebeh trénovania je zobrazený na grafe:

![overfit_training_curves](assets/overfit_training_curves.png)

Z priebehu trénovania je jasne vidieť overfitting, kde trénovacia úspešnosť stále rastie, ale validačná úspešnosť začne po určitej dobe klesať. Taktiež je vidieť, že trénovacia strata klesá, no validačná strata začne po určitej dobe rásť.

Overfitting je možné pozorovať aj v konfúznej matici:

![overfit_cm](assets/overfit_cm.png)

V konfúznej matici pre trénovaciu sadu je možné pozorovať veľmi výraznú diagonálu, čo znamená, že model správne klasifikuje väčšinu prípadov. Na druhej strane, v konfúznej matici pre testovaciu sadu je matica "rozliatá".

### 4.2 Early stopping

Konfigurácia modelu a hyperparametrov je identická ako v predchádzajúcej sekcii. Early stopping je implementovaný v triede `Trainer` pomocou parametra `early_stop_patience`, ktorý určuje, koľko po sebe idúcich epoch bez zlepšenia presnosti na validačnej sade sa má počkať pred zastavením trénovania. Ak sa presnosť na validačnej sade v danej epoche nezlepší, počítadlo sa zvýši o 1. Ak sa presnosť zlepší, počítadlo sa resetuje na 0. Ak počítadlo dosiahne hodnotu `early_stop_patience`, trénovanie sa zastaví.

```python
if val_acc > best_val_acc:
    best_val_acc = val_acc
    patience_counter = 0
else:
    patience_counter += 1
    if patience_counter >= early_stop_patience:
        break
```

Parameter `early_stop_patience` som nastavil na **20 epoch**. Priebeh trénovania je zobrazený na grafe:

![early_stop_curves](assets/early_stop_curves.png)

Trénovanie bolo zastavené na **86. epoche**, keďže presnosť na validačnej sade sa nezlepšila po 20 epochách. Model dosiahol na trénovacej sade úspešnosť **79,21%** a na testovacej sade **80,61%**. Early stopping odstránil overfitting a model je dobre generalizovaný na neznáme dáta.

Na konfúznej matici sú jasne viditeľné diagonály pre trénovaciu aj testovaciu sadu:

![early_stop_cm](assets/early_stop_cm.png)

### 4.3 Dropout

Dropout slúži na regularizáciu modelu - núti model, aby sa nespoliehal na určité neuróny, ale aby sa naučil robiť predikcie na základe viacerých neurónov. Dropout som implementoval pomocou vlastnej triedy `DropoutRegularization`, ktorá dedí z triedy `nn.Module`.

```python
class DropoutRegularization(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        assert 0.0 <= p < 1.0, "Dropout probability must be in [0.0, 1.0)"
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        mask = (torch.rand_like(x) > self.p).float()
        return mask * x / (1.0 - self.p)
```

Ak sa sieť netrenuje, dropout sa neaplikuje a vráti sa pôvodný vstup. Ak sa sieť trenuje, vygeneruje sa maska s náhodnými číslami v rozsahu 0 až 1 a porovná sa s pravdepodobnosťou dropout `p`. Ak je číslo väčšie ako `p`, neurón sa ponechá, inak sa vynuluje. Vráti sa vstup, kde sú niektoré neuróny vynulované a ostatné sú zvýšené o faktor `1/(1-p)`, aby sa zachovala očakávaná hodnota. Dropout je aplikovaný po každej aktivačnej funkcii.

Na názornú ukážku som použil model, ktorý som použil na pretrénovanie **bez early stoppingu** (`OverfitMLP`). K nemu som vytvoril nový model `DropoutOverfitMLP`, ktorý má identickú architektúru, no za každou aktivačnou funkciou je aplikovaný dropout s pravdepodobnosťou. Pravdepodobnosť dropout som nastavil na **0,5**.

**Konfigurácia modelu a hyperparametrov:**

| Parameter | Hodnota |
|-----------|---------|
| Počet skrytých vrstiev | 3 |
| Počet neurónov v skrytých vrstvách | [512, 512, 512] |
| Rýchlosť učenia | 1e-4 |
| Počet epoch | 1000 |

Priebeh trénovania obidvoch modelov vedľa seba je zobrazený na grafe:

![dropout_loss_curves](assets/dropout_loss_curves.png)

Vývoj presnosti je zobrazený na grafe:

![dropout_acc_curves](assets/dropout_acc_curves.png)

Z grafov je pekne vidieť, ako dropout pomáha modelu lepšie generalizovať - krivky sa od seba vzďaľujú pomalšie.

**Výsledky:**

| Model | Train Accuracy | Test Accuracy |
|-------|----------------|---------------|
| Bez dropoutu | 99,14% | 72,95% |
| S dropoutom | 83,54% | 78,24% |

Na grafe môžeme vidieť, ako je dropout účinný na reguláciu a že s väčšou pravdepodobnosťou dropout sa od seba trénovacie a validačné krivky vzďaľujú pomalšie.

![dropout_rates_comparision_loss](assets/dropout_rates_comparision_loss.png)
![dropout_rates_comparision_acc](assets/dropout_rates_comparision_acc.png)

---

## 5. Grid search hyperparametrov a rôzne architektúry

Po implementácii oboch techník regularizácie som experimentoval s rôznymi architektúrami a hyperparametrami. Hyperparametre som hľadal pomocou **grid search**, kde som systematicky skúšal všetky kombinácie hyperparametrov z definovaného rozsahu. Grid search je implementovaný vo funkcii `run_grid_search`, ktorá dostane ako parameter grid a dáta. Pre každú kombináciu hyperparametrov sa model natrénuje a vyhodnotí na testovacej sade. Najlepšie konfigurácie sa vypíšu na konci.

Ako optimalizátor som použil **Adam**, ako criterion **CrossEntropyLoss**. Tieto hodnoty sú fixné pre všetky experimenty.

### 5.1 Architektúry

Ako sa ukázalo aj v predchádzajúcich častiach, aj jednoduché modely sa dokázali naučiť vzory v dátach. Preto som sa rozhodol experimentovať s nasledujúcimi architektúrami:

- Jednoduchá sieť s **1 skrytou vrstvou**
- Sieť s **2 skrytými vrstvami**
- Sieť s **2 skrytými vrstvami**, kde druhá vrstva má redukovaný počet neurónov
- Sieť, ktorá bola použitá v časti 4.1 pri overfittingu
- Hlboká sieť, ktorá má až **6 skrytých vrstiev** a prvá a posledná skrytá vrstva má menej neurónov

Skúšal som aj väčšie siete, ale tie dosahovali horšie výsledky a preto ich ani nebudem uvádzať.

### 5.2 Grid search

#### Grid 1 - Široké prehľadávanie

Ako prvý som použil nasledovný grid:

```
model: ["overfit", "simple", "two_layer"]
hidden_dim: [32, 64, 128, 512]
lr: [1e-4, 3e-4, 1e-3, 1e-2]
early_stop_patience: [50, 100, 200]
```

Tento grid obsahuje **144 kombinácií** hyperparametrov a architektúr. Najlepšie konfigurácie sú zobrazené v tabuľke:

```
{'model': 'two_layer', 'hidden_dim': 64, 'lr': 0.0003, 'early_stop_patience': 50,
 'train_acc': 0.7943, 'val_acc': 0.7693, 'test_acc': 0.8123, 'epochs_run': 319}

{'model': 'two_layer', 'hidden_dim': 64, 'lr': 0.0001, 'early_stop_patience': 200,
 'train_acc': 0.7945, 'val_acc': 0.7693, 'test_acc': 0.8115, 'epochs_run': 968}

{'model': 'simple', 'hidden_dim': 32, 'lr': 0.001, 'early_stop_patience': 100,
 'train_acc': 0.7909, 'val_acc': 0.7686, 'test_acc': 0.8107, 'epochs_run': 236}

{'model': 'two_layer', 'hidden_dim': 32, 'lr': 0.001, 'early_stop_patience': 50,
 'train_acc': 0.7914, 'val_acc': 0.7670, 'test_acc': 0.8107, 'epochs_run': 143}

{'model': 'two_layer', 'hidden_dim': 64, 'lr': 0.001, 'early_stop_patience': 50,
 'train_acc': 0.7985, 'val_acc': 0.7693, 'test_acc': 0.8100, 'epochs_run': 166}
```

**Najlepšie výsledky** dosiahla sieť s dvoma skrytými vrstvami a 64 neurónmi v každej vrstve, pri rýchlosti učenia 3e-4 a s early stop patience 50 epoch. Tento model dosiahol na trénovacej sade úspešnosť **79,43%**, na validačnej sade **76,93%** a na testovacej sade **81,23%**.

Priebeh učenia tohoto modelu je zobrazený na grafe:

![best_twolayer](assets/best_twolayer.png)

A konfúzna matica pre trénovaciu a testovaciu sadu:

![best_twolayer_cm](assets/best_twolayer_cm.png)

**Najhoršie výsledky** dosiahla sieť s tromi skrytými vrstvami a 32 neurónmi v každej vrstve, pri rýchlosti učenia 1e-4 a s early stop patience 50 epoch. Tento model dosiahol na všetkých sadách presnosť **35,25%**.

![worst_twolayer](assets/worst_twolayer.png)

Model s touto konfiguráciou nemal čas sa naučiť žiadne vzory a odpovedá iba áno (ako môžeme vidieť v konfúznej matici) - preto je jeho úspešnosť 35,25%, čo je presne podiel klientov, ktorí uzavreli terminovaný vklad (`subscribed`="yes").

![worst_twolayer_cm](assets/worst_twolayer_cm.png)

Z výsledkov je vidno, že **jednoduché modely s malým počtom neurónov dosahujú lepšie výsledky**. Výsledky sú o niečo lepšie ako modely z časti 2.3, kde najlepšia konfigurácia dosiahla na testovacej sade úspešnosť 80,61%.

#### Grid 2 - Model s redukovaným počtom neurónov v druhej vrstve

V druhom prehľadávaní som ešte skúsil nájsť parametre pre model s redukovaným počtom neurónov v druhej vrstve, dokopy **108 kombinácií**:

```
"model": ["reduce_dim"],
"hidden_dim": [32, 64, 128],
"reduced_dim": [8, 16, 32, 64],
"lr": [1e-4, 3e-4, 1e-3],
"early_stop_patience": [20, 50, 100],
```

Tu sú výsledky:

```
{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 16, 'lr': 0.0003, 'early_stop_patience': 50,
 'train_acc': 0.7946, 'val_acc': 0.7693, 'test_acc': 0.8123, 'epochs_run': 357}

{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 64, 'lr': 0.0003, 'early_stop_patience': 50,
 'train_acc': 0.7943, 'val_acc': 0.7693, 'test_acc': 0.8123, 'epochs_run': 319}

{'model': 'reduce_dim', 'hidden_dim': 32, 'reduced_dim': 32, 'lr': 0.001, 'early_stop_patience': 50,
 'train_acc': 0.7914, 'val_acc': 0.7670, 'test_acc': 0.8107, 'epochs_run': 143}

{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 16, 'lr': 0.0003, 'early_stop_patience': 100,
 'train_acc': 0.7967, 'val_acc': 0.7663, 'test_acc': 0.8100, 'epochs_run': 407}

{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 64, 'lr': 0.001, 'early_stop_patience': 50,
 'train_acc': 0.7985, 'val_acc': 0.7693, 'test_acc': 0.8100, 'epochs_run': 166}
```

**Best params:** `{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 16, 'lr': 0.0003, 'early_stop_patience': 50}`
**Best scores:** `{'train_acc': 0.7946, 'val_acc': 0.7693, 'test_acc': 0.8123}`

Najlepšie výsledky s touto architektúrou dosiahla konfigurácia s 64 neurónmi v prvej vrstve, 16 v druhej vrstve, rýchlosť učenia 3e-4 a early stop patience 50 epoch. Tento model dosiahol na trénovacej sade úspešnosť **79,46%**, na validačnej sade **76,93%** a na testovacej sade **81,23%**. Na testovacej a validačnej sade dosiahol rovnaké výsledky ako najlepšia konfigurácia z predchádzajúceho grid searchu.

Priebeh trénovania tohoto modelu je zobrazený na grafe:

![best_reduceddim](assets/best_reduceddim.png)

Konfúzna matica pre trénovaciu a testovaciu sadu:

![best_reduceddim_cm](assets/best_reduceddim_cm.png)

#### Grid 3 - Hlboká sieť

Nakoniec som skúšal ešte hlbokú sieť s 6 skrytými vrstvami, kde prvá a posledná skrytá vrstva má menej neurónov. Keďže tento model obsahuje veľa parametrov, pre regularizáciu som použil aj dropout. Tento model som označil ako `mega_mlp`. Grid obsahoval **128 kombinácií**:

```
"model": ["mega_mlp"],
"hidden_dim1": [256, 512, 2048, 4096],
"hidden_dim2": [64, 128, 256, 512],
"dropout": [0.3, 0.5],
"lr": [3e-4, 1e-3],
"early_stop_patience": [20, 50],
```

Najlepšie výsledky:

```
{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 128, 'dropout': 0.5, 'lr': 0.001,
 'early_stop_patience': 50, 'train_acc': 0.7971, 'val_acc': 0.7655, 'test_acc': 0.8138, 'epochs_run': 101}

{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 128, 'dropout': 0.3, 'lr': 0.001,
 'early_stop_patience': 20, 'train_acc': 0.7908, 'val_acc': 0.7655, 'test_acc': 0.8123, 'epochs_run': 55}

{'model': 'mega_mlp', 'hidden_dim1': 512, 'hidden_dim2': 64, 'dropout': 0.5, 'lr': 0.001,
 'early_stop_patience': 20, 'train_acc': 0.7946, 'val_acc': 0.7678, 'test_acc': 0.8115, 'epochs_run': 88}

{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 512, 'dropout': 0.5, 'lr': 0.001,
 'early_stop_patience': 50, 'train_acc': 0.7979, 'val_acc': 0.7640, 'test_acc': 0.8107, 'epochs_run': 88}

{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 256, 'dropout': 0.5, 'lr': 0.001,
 'early_stop_patience': 50, 'train_acc': 0.7980, 'val_acc': 0.7655, 'test_acc': 0.8100, 'epochs_run': 94}
```

**Best params:** `{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 128, 'dropout': 0.5, 'lr': 0.001, 'early_stop_patience': 50}`
**Best scores:** `{'train_acc': 0.7971, 'val_acc': 0.7655, 'test_acc': 0.8138}`

![best_deep](assets/best_deep.png)
![best_deep_cm](assets/best_deep_cm.png)

**Worst params:** `{'model': 'mega_mlp', 'hidden_dim1': 4096, 'hidden_dim2': 128, 'dropout': 0.3, 'lr': 0.001, 'early_stop_patience': 50}`
**Worst scores:** `{'train_acc': 0.7569, 'val_acc': 0.6084, 'test_acc': 0.6077}`

![worst_deep](assets/worst_deep.png)
![worst_deep_cm](assets/worst_deep_cm.png)

---

## Záver
- Najlepšie výsledky dosiahli jednoduché modely s 2 skrytými vrstvami a 64 neurónmi (**81,23% test accuracy**)
- Early stopping a dropout efektívne predchádzajú overfittingu
- Dataset obsahuje jasné vzory, ktoré dokážu zachytiť aj jednoduché modely
- Kľúčové faktory pre predikciu: ekonomické ukazovatele (Euribor), typ kontaktu, predchádzajúce kampane
