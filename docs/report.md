# SUNS Zadnanie 1
Michal Balogh, xbaloghm1@stuba.sk
Oktober 2025

## 1. Nacitanie dat, predspracovanie, natrenovanie jednoducheo modelu a evaluacia
Data su nacitane a spracovavane triedou `DataProcessor`, ktora je implementovana v subore `data_processor.py`.
Trieda zahrna vsetky kroky predspracovania dat a ma rozne konfiguracie, ktore sluzia na experimentovanie s datami.

### 1.1 Základná analýza datasetu
Ako prve sa pomocou tejto triedy nacitaju data. Data obsahuju informácie o bankovom marketingu s cieľom predpovedať, či klient uzavrie terminovaný vklad. Dataset obsahuje 13140 riadkov s 21 stĺpcami, pričom cieľová premenná je `subscribed`, ktora moze nadobudnut dve hodnoty - `yes` a `no` (binárna klasifikácia).

Dataset obsahuje nasledujúce typy premenných:
- **Numerické (10)**: age, duration, campaign, pdays, previous, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed
- **Kategorické binárne (4)**: default, housing, loan, subscribed (cieľ)
- **Kategorické nominálne (7)**: job, marital, education, contact, month, day_of_week, poutcome

### 1.2 Identifikácia problémov v dátach

#### Nerealistické hodnoty
Po inspekcii numerickych stlpcov a grafickom zobrazeni pomocou boxplotov boli identifikovane nasledovne problemy:
Data obsahovali chybne hodnoty, napriklad zaporny vek. Tie boli odstranene pomoocou nasledujucich pravidiel:
    - age: hodnota musi byt v intervale <18, 100>
    - duration: obsahuje sice zaporne hodnoty, ale neskor odstranime cely stlpec, takze nie je potrebne robit ziadne upravy
    - pdays: hodnota musi byt v intervale <0, 999> (999 znamena, ze klient nebol predtym kontaktovany)
    - previous: hodnota musi byt v intervale <0, 100> Oznacuje pocet predchadzajucich kontaktov, takze by nemala byt zaporna ani prilis vysoka
Toto odstranenie je implementovane v metode `remove_unrealistic_values` a ako parameter je mozne experimentovat aj s inymi pravidlami.
Toto nastavenie odstranilo iba 51 (0,39%) hodnot, co je pozitivne, lebo neprichadzame o vela informacii.

#### Outliers
Na detekciu outlierov som pouzil kvartilove rozpatie (IQR) a pravidlo 1.5 * IQR. Jedntolive stlpce obsahovali nasledovne pocty outlierov:
![outliers](outliers.png)


Dokopy je v datach 3873 (29.59%) outliers. Odstranenim by sme prisli o velke mnozstvo dat. Odstranenie outlierov je implementovane v metode `remove_outliers` a ako parameter je mozne nastavit metodu ako spracovat outliers. Mozne hodnoty su:
- 'remove': odstranenie outlierov
- 'clip': obrezanie hodnot na hranice IQR
- None: ziadne spracovanie outlierov

#### Chýbajúce hodnoty
Stĺpec `euribor3m` obsahoval az 49.80% chýbajúcich hodnôt, co je prilis vela, preto bol tento stlpec odstraneny
Zo zvysnych dat bolo odstraneych len 40 riadkov s chybajucimi hodnotami. Toto je implementovane pomocou metody `handle_missing_values` kde sa da nastavit, ktore stlpce odstanit, alebo threshold po akom sa maju odstranit stlpce s chybajucimi hodnotami.

Na triede `DataProcessor` je implementovana aj metoda `remove_unknown` ktora odstrani vsetky riadky, ktore obsahuju hodnotu 'unknown' (alebo nastavenu hodnotu) v kategorickych stlpcoch. Toto odstranenie vsak odstrani az 3129 riadkov, preto som sa rozhodol tuto metodu nepouzit. Okrem toho, hodnota 'unknown' moze niesť dôležitú informáciu, napríklad že klient neuviedol svoju prácu alebo vzdelanie naschval, čo môže byť relevantné pre pochopenie jeho správania.

#### Zakodovanie specialnej hodnoty 999 v stlpci `pdays`
Hodnota 999 v stlpci `pdays` indikuje, že klient nebol predtym kontaktovny. Lenze tato hodnota je velmi daleko od ostatnych hodnot, ktore su z intervalu <0, 27>.
Metoda `handle_pdays_999` umoznuje experimentovat s tym, ako tuto hodnotu spracovat. Mozne hodnoty su:
- 'median': nahradenie medianom
- 'mean': nahradenie priemerom
- nahradenie hodnotou, ja som experimentoval s -1 alebo 0

#### Odstranenie stlpca `duration`
Ako uvadza zadanie, stlpec `duration` by nemal byt pouzity pri predikcii, pretoze jeho hodnota nie je znama pred zavolanim klienta. Okrem toho, tento stlpec ma vysoku korelaciu s cielovou premennou (0.48), co znamena, ze by mohol sposobit data leakage. Preto som sa rozhodol tento stlpec odstranit.

#### Odstranenie dalsich stlpcov
Trieda umoznuje pomocou metody `drop_additional_columns` odstranit aj ine stlpce, ktore by mohli sposobit data leakage, alebo su irelevantne.

### 1.3 Kodovanie kategorických premenných
Pre binarne kategoricke premenné som pouzil nasledujuce kodovanie:
- 'yes'=1
- 'no'=0,
- 'unknown'=-1
Pre ostatne kategoricke premenné som pouzil one-hot encoding, kde kazda kategoria je reprezentovana vlastnym binarnym stlpcom.

### 1.4 Rozdelenie dát na vstupne (X) a vystupne (y) datove mnoziny
Cielova premenná `subscribed` je oddelena od vstupnych premenných. Nasledne su data rozdelené na trénovaciu, validačnú a testovaciu množinu pomocou stratifikovaného rozdelenia, aby sa zachoval pomer tried v každej množine. Toto rozdelenie a všetky predchádzajúce kroky sú implementované v metóde `get_processed_data_splits`, ktore vracia rovno slovnik s predspracovanymi datami, oddelenymi na X a y, a rozdelenymi na train, val a test v specifikovanych pomeroch pomocou parametrov `test_size` a `val_size` (`train_size` je implicitne dopocitane).

Okrem toho tato metoda aj umoznuje data normalizovat alebo standardizovat pomocou parametra `scale_method`, ktory moze nadobudnut hodnoty:
- 'minmax': Min-Max normalizacia
- 'standard': Standardizacia
- None: ziadne skálovanie
Obidve su implementovane pomocou kniznice sklearn a to triedami `MinMaxScaler` a `StandardScaler`. Tie sa naucia iba na trenovacich datach a nasledne sa aplikuju na validacnu a testovaciu mnozinu.

## 2. Trenovanie jednoducheho modelu a experimentovanie s predspracovanim

Z kniznice sklearn som pouzil na experimentovanie viacere modely. Boli pouzite nasledovne modely:
- Logistic Regression - linearny model, ktory hlada linearnu hranicu medzi triedami a pouziva sigmoid funkciu na predikciu pravdepodobnosti
- Decision Tree - model, ktory rozdeluje data na zaklade hodnot atributov (pocita pre ne entropiu) a podla toho vytvara rozhodovacie pravidla (if-else)
- Random Forest - ensemble model, ktory kombinuje viacero rozhodovacich stromov a zlepsuje tak presnost, vysledok vznikne hlasovanim jednotlivych stromov
- K-Nearest Neighbors - novy bod sa klasifikuje na zaklade triedy jeho najblizsich susedov
- Gradient Boosting - ensemble model, ktory postupne uci slabšie modely a kombinuje ich do silnejšieho
- Neural Network (MLP) - viacvrstvova perceptronova siet

Nastavenie dat bolo nasledovne (neskor v text je oznacovane za "zakladne"):
- odstranenie nerealistickych hodnot
- ziadne spracovanie outlierov
- odstranenie chybajucich hodnot
- odstranenie stlpca duration
- Standarizacia pomocou StandardScaler

Pre toto nastavenie dat som dosiahol nasledovne vysledky:
![data_config_baseline](data_config_baseline.png)

### 2.1 Testované konfigurácie predspracovania
V nasledujucej tabulke su uspesnosti modelov na roznych konfiguraciach dat. Experimenty je mozne zopakovat v subore `data_processing.ipynb`. Konfiguracie popisuju zmeny oproti nastaveniu z predchadzajucej sekcie. Detaily konfiguracie su v subore `data_processing.ipynb` pod sekciou `1.* Experimenting with different data processing configurations`.
![table_data_configs](data_configs.png)
Prvy riadok, kde nebol odstraneny stlpec `duration`, ma vyrazne lepsie vysledky, ale ako uz bolo spominane, tento stlpec ovplynuje cielovu premennu a je pouzity len na testovacie ucely. Najlepsi riadok okrem toho je konfiguracia s odstranenim outlierov - co je pravdepobodne preto, ze odstranie outlierov odstrani velky pocet riadkov, a na malej mnozine s jednoduchsimi vzormi sa modely lepsie naucia. Odstranenie outlierov vsak znamena, ze prichadzame o 29.59% dat, co je dost velka strata. Preto ani tato konfiguracia nebola zvolena ako finalna.

Treti najlepsi riadok bola konfiguracia bez pouzitia skalovania dat. Toto je pravdepodobne preto, ze modely ako Decision Tree, Random Forest a Gradient Boosting nie su na skálovanie dat citlive. Na druhej strane, modely ako Logistic Regression a MLP ziskali na skalovani dat alebo clippingu outlierov. Preto som sa rozhodol pouzit standardizaciu dat, kedze v dalsich castiach sa bude trenovat neuronova siet.

Zaujimavy je aj fakt, ze riadok s odstranenim hodnot 'unknown' dosahuje najhorsie vysledky. To potvrdzuje nasu hypotezu, ze hodnota 'unknown' moze niesť dôležitú informáciu.

Kodovanie hodnoty 999 v stlpci `pdays` neprinieslo ziadne zasadne zmeny. Je to pravdepodobne preto, ze az 91% riadkov v tomto stlpci nadobuda hodnotu 999, takze zmena tejto hodnoty na inu nema velky efekt.

Z tabulky taktiez mozeme vidiet, ze najlepsie vysledky dosahuje model Gradient Boosting, tesne nasledovany logistickou regresiou.
Tieto dva modely budu pouzite v dalsich castiach na detailnejsiu analyzu.


## 2.2 Experimentovanie s rozdelenim datovych mnozin
Experimenty su implementovane v subore `data_processing.ipynb` v sekcii `1.7 Experimenting with different data splits`.
Systematicky som testoval rozne pomery train:test od 95:5 az po 0.1:99.9. V kazdom experimente som pouzil zakladne predspracovanie dat a modely ako v predchadzajucej sekcii.

Vysledku su zobrazene pomocou heatmapy:
![split_size_heatmap](split_size_heatmap.png)

Aj ked sa moze zdat, ze aj pri naozaj malej trenovacej sade (0.1% - 1%) dosahovali modely presnost (accuracy) okolo 65%-75%, tato uspesnot len hovori o tom, ze model sa naucil odpovedat na kazdy pripad "no", co je v tomto pripade spravna odpoved 65% pripadov. Toto mozme vidiet v konfuznej matici napriklad pre logisticku regresiu s trenovacou sadou 0.1% (len 9 vzoriek), ktora dosahuje 76.87% uspesnost:
![confusion_matrix_log_reg_tiny_training_split](confusion_matrix_log_reg_tiny_training_split.png)

Taktiez to potvrdzuje fakt, ze dosahuje len 4% recall pre triedu "yes" (subscribe). To znamena, ze z vsetkych pripadov, kde klient skutocne uzavrel terminovany vklad, model spravne identifikoval len 4% z nich. To znamena, ze takyto model nie je schopny efektivne rozpoznat klientov, ktori by mohli prejavit zaujem o terminovany vklad.

No mensie trenovacie datove sady, uz okolo 10%-20% dosahuju uspesnost okolo 80%. To moze znacit, ze dataset má jasné a jednoduche vzory, ktoré môžu byť zachytené aj menšími množinami dát. Taktiež to môže naznačovať vysokú redundanciu v dátach, kde veľa príkladov je veľmi podobných.

Pre neuronovu siet, ktora je citlivejsia na velkost trenovacej sady mozeme sledovat, ze dosahuje najlepsiu presnost pri velkosti trenovacej sady okolo 80%. S vacsou trenovacou sadou dochadza k overfittingu a pri mensich velkostiach zas nema dostatok dat na naucenie sa vzorov.

## 2.3 Najlepsie modely
V sekcii 2.1 sme identifikovali, ze najlepsie modely su Gradient Boosting a Logistic Regression.
![gradient_boost_conf_mat](gradient_boost_conf_mat.png)
![log_reg_conf_mat](log_reg_conf_mat.png)
Metrika recall pre triedu "yes" (subscribe) je pre Gradient Boosting 49% a pre Logistic Regression 48%. To znamena, ze z vsetkych pripadov, kde klient skutocne uzavrel terminovany vklad, model Gradient Boosting spravne identifikoval 49% z nich a model Logistic Regression 48% z nich. V praxi to znamena, ze ak by banka pouzila model na identifikaciu potencialnych klientov, stratila by priblizne polovicu z nich, pretoze model by ich nespravne klasifikoval ako bez zaujmu o terminovany vklad.


# 3. EDA

Na exploracnu analyzu dat som vyuzil uz spominanu triedu `DataProcessor`, ktora zjednodusila pracu s datami. Na niektore hladanie vztahov medzi premennymi som pouzil data pred spracovanim (napriklad pred odstranenim outlierov alebo zakodovanim kategorickych premennych). EDA je implementovana v subore `eda.ipynb`.

## 3.1 Cieľová premenná

Dáta obsahujú výraznú nerovnováhu tried - až 64.7% klientov neuzavrelo terminovaný vklad (`subscribed='no'`), zatiaľ čo len 35.3% uzavrelo vklad (`subscribed='yes'`). Pomer tried je približne 1.8:1.

![target_var_pie](target_var_pie.png)

Na tuto nerovnovahu je potrebne mysliet pri tvoreni modelov a taktiez vyhodnocovani presnosti.


## 3.2 Histogramy jednotlivych premennych

Ako dalsie som vizualizoval distribuciu jednotlivych premennych pomocou histogramov. Tieto histogramy su zobrazené v subore `eda.ipynb` v sekcii `2.1 Histograms of individual variables`. Taktiez som k nim pridal boxplot pre cielovu premennu, aby bolo vidiet, ako sa rozdelenie jednotlivych premennych lisi podla toho, ci klient uzavrel terminovany vklad alebo nie.

Ukazka pre stlpec `age`:
![age_distrib](age_distrib.png)

Z boxplotu vidime, ze stlpec `age` obsahuje outliers. Po odstraneni outlierov sa rozdelenie stlpec `age` zmeni na:

![age_distrib_no_outliers](age_distrib_no_outliers.png)

Zvysne histogramy sa daju ziskat spustenim buniek v `eda.ipynb` v sekcii 2.2 `Histograms and box plots for numeric features`.

Aby som lepsie pochopil vztahy premmenych a ich vplyv na cielovu premennu, zobrazil som si aj kategoricke premenné. Tieto su zobrazené v sekcii `2.3 Bar plots for categorical features` v `eda.ipynb`.

Uz len z tejto jednoduchej analyzy je zrejme, ze studenti a dôchodcovia maju vyrazne vyssiu pravdepodobnost uzavretia vkladu.
![subsripiton_rate_job](subscription_rate_job.png)

Taktiez vieme povedat, ze klienti bez ziadneho vzdelania (`iliterate`) uzavreli vklad v 100% pripadov (no su len styria).
![subscription_rate_edu](subscription_rate_edu.png)

Dalsi zaujimavy zaver je, ze zo vsektych ludi, iba jeden priznal, ze ma nesplateny dlh (stĺpec `default`). No az 18.3% ludi nechcelo na otazku zodpovedat (hodnota `unknown`). Toto moze znamenat, ze ludia s nesplatenymi dlhmi nechcu tuto informaciu zverejnit, co moze byt relevantne pre ich ochotu uzavriet terminovany vklad.
![subscription_rate_default](subscription_rate_default.png)

Taktiez mozeme pozorovat, ze ludia bez nesplatenych dlhov maju vyssiu pravdepodobnost uzavretia vkladu, co moze byt napriklad preto, ze tito ludia su pravdepodobne financne zodpovednejsi.


#### Vek klientov a ich zamestnanie
Klientov som rozdelil do vekovych skupin, a z toho jasne vidno, ze najvyssia miera uspechu je v najstarsiej vekovej skupine 65+ (až vyšše 80% úspešnosť), nasledovaná skupinou 18-25. To potvrdzuje aj druhy graf, kde najviac uzatvarali vklad studenti a dôchodci

![subscription_rate_by_age_and_job](subscription_rate_by_age_and_job.png)

Moja interpretacia tychto zisteni je to, ze starsi klienti maju viac uspor a nepotrebuju az tak okamzite vyuzivat peniaze. Mladsi klienti na druhu stranu potrebuju zarobit peniaze na dom, auto, rodinu, a zivia ich (aspon ciastocne rodicia) a preto peniaze co nasetria mozu vlozit do terminovaneho vkladu.

## 3.3 Korelacie medzi jednotlivymi premennymi
Ako dalsie som si vytvoril korelacnu maticu medzi vsetkymi numerickymi premennymi. Korelacie su zobrazené v sekcii `2.5 Correlation between numeric features` v `eda.ipynb`.

![correlation_matrix](features_corelation_matrix.png)

Hondoty ktore spolu koreluju pozitivne su tmavou cervenou a negativne tmavou modrou. Niektore silne korelovane vztahy budeme skumat dalej. Vacsina vlasnosti, ktore spolu silne koreluju, su ekonomicke faktory. Silnejsia negativna korelacia, ktore nie je ekonoicka je medzi `previous` a `pdays` (-0.69). Ta je ale pravdepobone sposobena tym, ze ak klient nebol nikdy kontaktovany, `pdays` nadobuda hodnotu 999 a `previous` hodnotu 0.

Vztah medzi `duration` a `subscribed` je zobrazeny pomocou boxplotu. Z nej jasne vidime, ze klienti, ktorym trvalo dlhsie hovorit s bankovym agentom, mali vyssiu pravdepodobnost uzavretia vkladu. To je vsak sposobene tym, ze ak clovek ma zaujem, pyta sa viac otazok a poskytuje udaje. Tento stlpec navyse nie je dostupny pri vybere klienta - preto je odstraneny.
![duration_vs_outcome](duration_vs_outcome.png)


## 3.3 Typ kontaktnej situacie

### Metódy kontaktu
Kontaktovanie klientov prostredníctvom telefónu (cellular) malo výrazne vyššiu úspešnosť v porovnaní s kontaktovaním cez pevnú linku (telephone). Na tento rozdiel vysvetlenie nemam. Mozno len to, ze ludia su viac dostupni na mobiloch.
![outcome_by_contact_method](outcome_by_contact_method.png)

### Pocet kontaktov
Analýza ukázala, že úspešnosť uzavretia vkladu klesá s rastúcim počtom kontaktov v aktuálnej kampani.

![trend_number_of_contacts](trend_number_of_contacts.png)

Moja interpretacia je to, ze ak ma clovek zaujem, rozhodne sa uz pri prvych kontaktov. Ak nema zaujem, dalsie kontaktovanie ho len viac odradzuje.
Miera ludi, ktory uzavreli vklad bola najvyššia pri prvom kontakte (nieco vyse 28%) a uz hned pri druhom klesla na približne 23%.


Graf dalej ukazuje, kolko kontaktov bolo v priemere potrebnych na uzavretie vkladu, vzhladom na minulu kampan. Najviac kontaktov bolo treba pri novych klientoch. Naopak, ak v minulosti uzavreli vklad, bolo jednoduchsie ich presvedcit znovu a stacilo najmenej kontaktov. A zase mozeme pozorovat trend, ze viac kontakov nezname lepsiu uspesnost, skor naopak.
![previous_vs_current_num_contacts](previous_vs_current_num_contacts.png)

## 3.4 Ekonomické faktory

Z ekonomickych faktorov som skumal najma `euribor3m`. Je to trojmesačná medzibanková úroková sadzba, za aku si medzi sebou banky poziciavaju peniaze. Ovplyvnuje rozne dalsie ekonomicke faktory. Ak je tato sadzba vysoka, poziciavanie penazi je drahsie. Ak je hodnota nizka, pozicky su lacnejsie a banky ponukaju vyhodnejsie investicne moznosti (ako napriklad terminovany vklad).

Nizsia hodnota `euribor3m` znamena, ze klienti su ochotnejsi investovat, pretoze ziskaju spat viac za ich investiciu. To potvrdzuje aj nasledujuci graf.
![euribor_regresion](euribor_regresion.png)
Na grafe mozeme pozorovat, ze s rastucou hodnotou `euribor3m` klesa miera uspesnosti kampane. Korelacia medzi tymito dvoma premennymi je az -0.429.

Tuto negativnu korelaciu mozeme pekne sledovat aj na dalsom grafe, kde je vyvoj `euribor3m` a miera uspesnosti kampane zobrazeny pocas jednotlivych mesiacov. Tam kde `euribor3m` klesa, miera uspesnosti kampane rastie a naopak.
![euribor_trend](euribor_trend.png)

Premenna `emp.var.rate` (employment variation rate) predstavuje zmenu miery zamestnanosti v ekonomike. Vyssia hodnota znamena, ze sa vytvara viac pracovnych miest a ekonomika rastie. Nizsia hodnota naopak znamena, ze sa stracuju pracovné miesta a ekonomika upada. Preto silne koreluje s `euribor3m` (0.96) ako mozeme vidiet na grafe. Banky zvysuju `euribor3m` ked ekonomika rastie. Naopak, ked ekonomika upada, banky znizuju `euribor3m`, aby podporili ekonomicky rast.
![euribor_vs_employment](euribor_vs_employment.png)

To mozeme tiez sledovat na korelaci medzi premennymi `nr.employed` (number of employed) a `euribor3m`. Vyssia hodnota `nr.employed` znamena, ze je viac ludi zamestnanych, co je pozitivny ekonomicky faktor. Tato hodnota silne koreluje s `euribor3m` (0.94).


## 3.5 Vzťahy medzi vzdelanim, rodinným stavom a nesplatenými pôžičkami

Vizualizacia vztahu medzi vzdelanim a rodinnym stavom klientov nad 30 rokov potvrdil ocakavany vysledok - ludia s vyssim vzdelanim su menej casto zenati/vydati a viac casto slobodni.
![marital_status_by_edu](marital_status_by_edu.png)

Co ale moze byt zaujimavejsie pre kampane je vztah medzi vzdelanim a nesplatenymi pozickami. Iba jeden z klientov sice priznal, ze ma nesplateny dlh, ale je pravdepobne, ze vacsina ludi, ktora nechcela tuto informaciu zverejnit (hodnota `unknown`), nesplateny dlh ma. Z grafu mozeme vidiet, ze ludia s vyssim vzdelanim maju mensiu pravdepodobnost, ze maju nesplatenu pozicku. Tomu sa vymika stlpec `illiterate`, ale ten obsahuje iba styri vzorky, preto ho treba brat s rezervou.
![unpaid_loan_by_edu](unpaid_loan_by_edu.png)

## 3.6 Zavery a odporúčania pre kampan

1. Cieľové skupiny: Zamerať sa prioritne na starších klientov (65+ rokov) a mladych (18-25), dôchodcov a studentov.

2. Preferovať kontakt cez mobilné telefóny pred pevnými linkami a limitovať počet kontaktov na maximálne 2-3 na klienta v rámci jednej kampane. Ak klient neprejaví záujem po druhom kontakte, je efektívnejšie presunúť zdroje na nových klientov.

3. Načasovanie kampaní: Plánovať kampane v obdobiach s nižšou hodnotou Euriboru, keď je vyššia pravdepodobnosť uzavretia terminovaného vkladu.

4. Zamerať sa prioritne na klientov, ktorí v minulosti reagovali pozitívne, keďže majú výrazne vyššiu pravdepodobnosť opätovnej pozitívnej reakcie.




## 4. Trenovanie neuronovej siete
Data som rozdelil na train, val a test s pomerom 80:10:10.
Vsetky experimenty su implementovane v subore `nn_model.ipynb`.

Optimalizator a criterion boli pouzite pre vsetky experimenty rovnake. Optimalizator Adam s rychlostou uceni a criterion CrossEntropyLoss. Preto nebudu uvadzane v tabulkach s konfiguraciami.

## 4.1 Overfitting
Architekturu som zvolil s viacerymi vrstvami a vacsim mnozstvom neuronov, aby sa model co najlepsie naucil vzory trenovacich dat. Model je implementovany pomocou kniznice PyTorch v triede `OverfitMLP`, ktora dedi od `nn.Module`.

Konfiguracia modelu a hyperparametre:
*tabulku*
pocet skrytych vrstiev: 3
pocet neuronov v skrytych vrstvach: [256, 256, 256]
aktivacna funkcia: ReLU
rychlost ucenia: 3e-4
pocet epoch: 2000
train accuracy: 99.43%
test accuracy: 70.57%

Model sa velmi dobre naucil trenovacie data, ale na testovacej sade dosahuje len 70.57% uspesnost, takze nema dobru schopnost generalizovat. Pri evaluaci na balancovanej testovacej sade, kde je pocet vzoriek z oboch tried rovnaky, dosahuje model  este mensiu uspesnost 67.82%.

Priebeh trenovania je zobrazeny na grafe:
![overfit_training_curves](overfit_training_curves.png)
Z priebehu trenovania je jasne vidiet overfitting, kde trenovacia uspesnost stale rastie, ale validačná uspesnost zacne po urcitej dobe klesat. Taktiez je vidiet, ze trenovacia strata klesa, no validačná strata zacne po urcitej dobe rast.

Overfitting je mozne pozorovat aj v konfuznej matici:
![overfit_cm](overfit_cm.png)
V konfuznej matici pre trenovaciu sadu je mozne pozorovat velmi vyraznu diagonalu, co znamena, ze model spravne klasifikuje vacsinu pripadov. Na druhej strane, v konfuznej matici pre testovaciu sadu je matica "rozliata".

## 4.2 Early stopping
Konfiguracia modelu a hyperparametrov je identicka ako v predchadzajucej sekcii (tabulka cislo ...).
Early stopping je implementovany v triede `Trainer` pomocou parametra `early_stop_patience`, ktory urcuje, kolko po sebe iducich epoch bez zlepsenia presnosti na validacnej sade sa ma pockat pred zastavenim trenovania. Ak sa presnost na validacnej sade v danu epochu nezlepsi, pocitadlo sa zvysi o 1. Ak sa presnost zlepsi, pocitadlo sa resetuje na 0. Ak pocitadlo dosiahne hodnotu `early_stop_patience`, trenovanie sa zastavi.

```py
if val_acc > best_val_acc:
    best_val_acc = val_acc
    patience_counter = 0
else:
    patience_counter += 1
    if patience_counter >= early_stop_patience:
        break
```

Parameter `early_stop_patience` som nastavil na 20 epoch. Priebeh trenovanie je zobrazeny na grafe:
![early_stop_curves](early_stop_curves.png)
Trenovanie bolo zastavene na 86. epoche, kedze presnost na validacnej sade sa nezlepsila po 20 epochach.
Model dosiahol na trenovacej sade uspesnost 79.21% a na testovacej sade 80.61%. Early stopping odstranil overfitting a model je dobre generalizovany na neznáme dáta.

Na konfuznej matici su jasno viditelne diagonaly pre trenovaciu aj testovaciu sadu:
![early_stop_cm](early_stop_cm.png)


## 4.4 Dropout
Dropout sluzi na regularizaciu modelu - nuti model, aby sa nespoliehal na urcite neurony, ale aby sa naucili robit predikcie na zaklade viacerych neuronov. Dropout som implementoval pomocou vlastnej triedy `DropoutRegularization`, ktora je pouzita dedi z triedy `nn.Module`.
```py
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
Ak sa siet netrenuje, dropout sa neaplikuje a vrati sa povodny vstup.
Ak sa siet trenuje, vygeneruje sa maska s nahodnymi cislami v rozsahu 0 az 1 a porovna sa s pravdepodobnostou dropout `p`. Ak je cislo vacsie ako `p`, neuron sa ponecha, inak sa vynuluje. Vrati sa vstup, kde su niektore neurony vynulovane a ostatne su zvysene o faktor `1/(1-p)`, aby sa zachovala ocakavana hodnota.
Dropout je aplikovany po kazdej aktivacnej funkcii.

Na nazornu ukazku som pouzil model, ktory som pouzil na pretrenovanie **bez early stoppingu** (`OverfitMLP`). K nemu som vytvoril novy model `DropoutOverfitMLP`, ktory ma identicku architekuru, no za kazdou aktivacnou funkciou je aplikovany dropout s pravdepodobnostou. Pravdepodonost dropout som nastavil na 0.5.
Konfiguracia modelu a hyperparametrov:
*tabulku*
pocet skrytych vrstiev: 3
pocet neuronov v skrytych vrstvach: [512, 512, 512]
lr: 1e-4
pocet epoch: 1000

Priebeh trenovania obidvoch modelov vedla seba je zobrazeny na grafe:
![dropout_loss_curves](dropout_loss_curves.png)

Vyvoj presnosti je zobrazeny na grafe:
![dropout_acc_curves](dropout_acc_curves.png)

Z grafov je pekne vidiet, ako dropout pomaha modelu lepsie generalizovat - krivky sa od seba vzdaluju pomalsie.

*Tabulka*
Model bez dropoutu dosiahol na trenovacej sade uspesnost 99.14% a na testovacej sade 72.95%.
Model s dropoutom dosiahol na trenovacej sade uspesnost 83.54% a na testovacej sade 78.24%.

Na grafe mozeme vidiet ako je dropout ucinny na regulaciu a, ze s vacsou pravdepodobnostou dropout sa od seba trenovacie a validacne krivky vzdalujú pomalsie.
![dropout_rates_comparision_loss](dropout_rates_comparision_loss.png)
![dropout_rates_comparision_acc](dropout_rates_comparision_acc.png)


## 5. Grid search hyperparametrov a rozne architektury
Po implementacii oboch technik regularizacie som experimentoval s roznymi architektúrami a hyperparametrami.
Hyperparametre som hladal pomocou grid search, kde som systematicky skusal vsetky kombinacie hyperparametrov z definovaneho rozsahu. Grid search je implementovany vo funkcii `run_grid_search`, ktora dostane ako parameter grid a data. Pre kazdu kombinaciu hyperparametrov sa model natrénuje a vyhodnoti na testovacej sade. Najlepsie konfiguracie sa vypisu na konci.

Ako optimalizator som pouzil Adam, ako criterion CrossEntropyLoss. Tieto hodnoty su fixne pre vsetky experimenty.

### 5.1 Architektury
Ako sa ukazalo aj v predchadzajucich castiach, aj jednoduche modely sa dokazali naucit vzory v datach. Preto som sa rozhodol experimentovat s nasledujucimi architekturami:
- Jednoducha siet s 1 skrytou vrstvou
- Siet s 2 skrytymi vrstvami
- Siet s 2 skrytymi vrstvami, kde druha vrstva ma redukovany pocet neuronov
- Siet, ktora bola pouzita v casti 4.1 pri overfittingu
- Hlboka siet, ktora ma az 6 skrytych vrstiev a prva a posledna skryta vrstva ma menej neuronov
Skusal som aj vacsie siete, ale tie dosahovali horsie vysledky a preto ich ani nebudem uvadzat.

### 5.2 Grid search

#### Grid 1 - siroke prehladavanie
Ako prvy som pouzil nasledovny grid:
model: ["overfit", "simple", "two_layer"]
hidden_dim: [32, 64, 128, 512]
lr: [1e-4, 3e-4, 1e-3, 1e-2]
early_stop_patience: [50, 100, 200]

Tento grid obsahuje 144 kombinacii hyperparametrov a architektur. Najlepsie konfiguracie su zobrazene v tabulke:
{'model': 'two_layer', 'hidden_dim': 64, 'lr': 0.0003, 'early_stop_patience': 50, 'train_acc': 0.7943289875984192, 'val_acc': 0.769348680973053, 'test_acc': 0.8122605681419373, 'epochs_run': 319}
{'model': 'two_layer', 'hidden_dim': 64, 'lr': 0.0001, 'early_stop_patience': 200, 'train_acc': 0.7945205569267273, 'val_acc': 0.769348680973053, 'test_acc': 0.8114942908287048, 'epochs_run': 968}
{'model': 'simple', 'hidden_dim': 32, 'lr': 0.001, 'early_stop_patience': 100, 'train_acc': 0.7908803820610046, 'val_acc': 0.7685824036598206, 'test_acc': 0.8107280135154724, 'epochs_run': 236}
{'model': 'two_layer', 'hidden_dim': 32, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7913593649864197, 'val_acc': 0.7670498490333557, 'test_acc': 0.8107280135154724, 'epochs_run': 143}
{'model': 'two_layer', 'hidden_dim': 64, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7985439300537109, 'val_acc': 0.769348680973053, 'test_acc': 0.8099616765975952, 'epochs_run': 166}

Najlepsie vysledky dosiahla siet s dvoma skrytymi vrstvami a 64 neuronmi v kazdej vrstve, pri rychlosti ucenia 3e-4 a s early stop patience 50 epoch. Tento model dosiahol na trenovacej sade uspesnost 79.43%, na validačnej sade 76.93% a na testovacej sade 81.23%.
Priebeh ucenia tohoto modelu je zobrazeny na grafe:
![best_twolayer](best_twolayer.png)
A konfuzna matica pre trenovaciu a testovaciu sadu:
![best_twolayer_cm](best_twolayer_cm.png)

Najhorsie vysledky dosiahla siet s troma skrytymi vrstvami a 32 neuronmi v kazdej vrstve, pri rychlosti ucenia 1e-4 a s early stop patience 50 epoch. Tento model dosiahol na vsetkych sadach dosiahol presnost 35.25%.
![worst_twolayer](worst_twolayer.png)
Model s touto konfiguraciou nemal cas sa naucit ziadne vzory a odpoveda iba ano (ako mozeme vidiet v konfuznej matici) - preto je jeho uspesnost 35.25%, co je presne podiel klientov, ktory uzavreli terminovany vklad (`subsribed`="yes").
![worst_twolayer_cm](worst_twolayer_cm.png)

Z vysledkov je vidno, ze jednoduche modely s malym poctom neuronov dosahuju lepsie vysledky. Vysledky su o nieco lepsie ako modely z casti 2.3, kde najlepsia konfiguracia dosiahla na testovacej sade uspesnost 80.61%.

#### Grid 2 - model s redukovanym poctom neuronov v druhej vrstve
V druhom prehladavani som este skusil najs parametre pre model s redukovanym poctom neuronov v druhej vrstve, dokopy 108 kombinacii:
"model": ["reduce_dim"],
"hidden_dim": [32, 64, 128],
"reduced_dim": [8, 16, 32, 64],
"lr": [1e-4, 3e-4, 1e-3],
"early_stop_patience": [20, 50, 100],

Tu su vysledky:
{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 16, 'lr': 0.0003, 'early_stop_patience': 50, 'train_acc': 0.7946163415908813, 'val_acc': 0.769348680973053, 'test_acc': 0.8122605681419373, 'epochs_run': 357}
{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 64, 'lr': 0.0003, 'early_stop_patience': 50, 'train_acc': 0.7943289875984192, 'val_acc': 0.769348680973053, 'test_acc': 0.8122605681419373, 'epochs_run': 319}
{'model': 'reduce_dim', 'hidden_dim': 32, 'reduced_dim': 32, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7913593649864197, 'val_acc': 0.7670498490333557, 'test_acc': 0.8107280135154724, 'epochs_run': 143}
{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 16, 'lr': 0.0003, 'early_stop_patience': 100, 'train_acc': 0.7967238426208496, 'val_acc': 0.7662835121154785, 'test_acc': 0.8099616765975952, 'epochs_run': 407}
{'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 64, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7985439300537109, 'val_acc': 0.769348680973053, 'test_acc': 0.8099616765975952, 'epochs_run': 166}

Best params: {'model': 'reduce_dim', 'hidden_dim': 64, 'reduced_dim': 16, 'lr': 0.0003, 'early_stop_patience': 50}
Best scores: {'train_acc': 0.7946163415908813, 'val_acc': 0.769348680973053, 'test_acc': 0.8122605681419373}
Najlepsie vysledky s touto architekturou dosiahla konfiguracia s 64 neuronmi v prvej vrstve, 16 v druhej vrstve, rychlost ucenia 3e-4 a early stop patience 50 epoch. Tento model dosiahol na trenovacej sade uspesnost 79.46%, na validačnej sade 76.93% a na testovacej sade 81.23%. Na testovacej a validacnej sade dosiahol rovnake vysledky ako najlepsia konfiguracia z predchadzajuceho grid searchu.

Priebeh trenovania tohoto modelu je zobrazeny na grafe:
![best_reduceddim](best_reduceddim.png)

Konfuzna matica pre trenovaciu a testovaciu sadu:
![best_reduceddim_cm](best_reduceddim_cm.png)

#### Grid 3 - hlboka siet
Nakoniec som skúšal ešte hlbokú sieť s 6 skrytými vrstvami, kde prvá a posledná skrytá vrstva má menej neuronov. Kedže tento model obsahuje veľa parametrov, pre regularizáciu som použil aj dropout.
Tento model som označil ako `mega_mlp`. Grid obsahoval 128 kombinácií:

"model": ["mega_mlp"],
"hidden_dim1": [256, 512, 2048, 4096],
"hidden_dim2": [64, 128, 256, 512],
"dropout": [0.3, 0.5],
"lr": [3e-4, 1e-3],
"early_stop_patience": [20, 50],

{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 128, 'dropout': 0.5, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7971070408821106, 'val_acc': 0.7655172348022461, 'test_acc': 0.8137931227684021, 'epochs_run': 101}
{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 128, 'dropout': 0.3, 'lr': 0.001, 'early_stop_patience': 20, 'train_acc': 0.7907845973968506, 'val_acc': 0.7655172348022461, 'test_acc': 0.8122605681419373, 'epochs_run': 55}
{'model': 'mega_mlp', 'hidden_dim1': 512, 'hidden_dim2': 64, 'dropout': 0.5, 'lr': 0.001, 'early_stop_patience': 20, 'train_acc': 0.7946163415908813, 'val_acc': 0.7678161263465881, 'test_acc': 0.8114942908287048, 'epochs_run': 88}
{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 512, 'dropout': 0.5, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7978733777999878, 'val_acc': 0.7639846801757812, 'test_acc': 0.8107280135154724, 'epochs_run': 88}
{'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 256, 'dropout': 0.5, 'lr': 0.001, 'early_stop_patience': 50, 'train_acc': 0.7979691624641418, 'val_acc': 0.7655172348022461, 'test_acc': 0.8099616765975952, 'epochs_run': 94}

Best params: {'model': 'mega_mlp', 'hidden_dim1': 256, 'hidden_dim2': 128, 'dropout': 0.5, 'lr': 0.001, 'early_stop_patience': 50}
Best scores: {'train_acc': 0.7971070408821106, 'val_acc': 0.7655172348022461, 'test_acc': 0.8137931227684021}

![best_deep](best_deep.png)
![best_deep_cm](best_deep_cm.png)

Worst params: {'model': 'mega_mlp', 'hidden_dim1': 4096, 'hidden_dim2': 128, 'dropout': 0.3, 'lr': 0.001, 'early_stop_patience': 50}
Worst scores: {'train_acc': 0.7568732500076294, 'val_acc': 0.6084291338920593, 'test_acc': 0.6076628565788269}
![worst_deep](worst_deep.png)
![worst_deep_cm](worst_deep_cm.png)


