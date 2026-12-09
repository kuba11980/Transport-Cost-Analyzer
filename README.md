# AI Transport Cost Analyzer

Aplikacja akademicka do analizy kosztów transportu drogowego, porównywania
przewoźników, wykrywania nietypowych stawek i prognozowania kosztów.

## Status projektu

Obecny etap obejmuje generator 5000 syntetycznych zleceń, zapis i odczyt CSV,
walidację danych, dashboard BI, porównywanie przewoźników, model prognozujący
koszty, detekcję potencjalnie zawyżonych stawek oraz symulator kosztów
transportu i ofert przewoźników. Dostępne jest również filtrowane raportowanie,
eksport analiz do pliku Excel, szczegółowa analiza kosztów i panel ustawień.

Wszystkie dane projektowe będą syntetyczne. Projekt nie wykorzystuje
rzeczywistych danych firmowych ani poufnych stawek. Odległości są
syntetycznymi przybliżeniami wyznaczanymi z położenia przykładowych miast
i losowego współczynnika drogowego; nie są rzeczywistymi trasami.
Kolumna `is_anomaly` oznacza rekordy, których koszt celowo podwyższono.
Nie jest używana jako cecha wejściowa modelu prognozującego.

## Technologie

- Python
- Streamlit
- Pandas i NumPy
- Scikit-learn
- Joblib
- Plotly
- OpenPyXL

## Wymagania

- Python 3.10 lub nowszy oraz `pip`
- Windows 11 do lokalnego uruchomienia zgodnie z instrukcjami poniżej
- Ubuntu i Python 3.12 w automatycznych testach GitHub Actions

## Instalacja i uruchomienie w Windows 11

Otwórz PowerShell w katalogu projektu i wykonaj:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jeśli system blokuje aktywację skryptu, można uruchomić środowisko bez
zmiany polityki wykonywania skryptów:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Po uruchomieniu Streamlit wyświetli lokalny adres aplikacji, zwykle
`http://localhost:8501`.

## Testy i CI

Testy uruchomisz z katalogu projektu:

```powershell
python -m pytest -q
```

Testy korzystają z danych syntetycznych tworzonych w testach lub z katalogów
tymczasowych. Nie wymagają lokalnego pliku
`data/generated/transport_orders.csv` ani modelu
`.artifacts/forecasting_model.joblib`. Aplikacja odtwarza brakujący zestaw CSV
przy pierwszym uruchomieniu i trenuje model, gdy nie ma pasującego lokalnego
artefaktu.

Workflow `.github/workflows/tests.yml` uruchamia testy na Ubuntu przy każdym
`push` i `pull_request`, używając Pythona 3.12 i zależności z
`requirements.txt`.

## Sprawdzenie działania

1. Upewnij się, że polecenie uruchomienia nie zwróciło błędu.
2. Otwórz adres lokalny podany przez Streamlit w przeglądarce.
3. Sprawdź, czy widoczny jest ekran powitalny po polsku i czy interfejs
   ma ciemne tło.
4. Zatrzymaj aplikację, naciskając `Ctrl+C` w PowerShell.

## Struktura projektu

- `app.py` — punkt wejścia i ekran powitalny.
- `.streamlit/config.toml` — konfiguracja ciemnego motywu Streamlit.
- `src/transport_analyzer/data/generator.py` — generator zleceń i anomalii.
- `src/transport_analyzer/data/schemas.py` — schemat, dane referencyjne
  i walidacja.
- `src/transport_analyzer/data/repository.py` — zapis i odczyt CSV.
- `src/transport_analyzer/analytics/kpi.py` — KPI liczone dla aktualnego
  wycinka danych, w tym ważony koszt/km.
- `src/transport_analyzer/analytics/filters.py` — łączne filtry dat,
  kierunków, przewoźników, typu pojazdu, typu transportu i odległości.
- `src/transport_analyzer/analytics/aggregations.py` — agregacje dla wykresów.
- `src/transport_analyzer/analytics/cost_analysis.py` — koszty kierunków,
  krajów, typów i przedziałów odległości oraz porównanie okresów.
- `src/transport_analyzer/analytics/carrier_analysis.py` — kohorty
  porównawcze, statystyki, ranking, odchylenia i potencjalne oszczędności.
- `pages/1_Pulpit.py` — dashboard BI w języku polskim.
- `pages/2_Analiza_kosztow.py` — filtrowana analiza kosztów, odchyleń opisowych,
  kierunków i zmian między okresami.
- `pages/3_Przewoznicy.py` — analiza porównawcza przewoźników.
- `src/transport_analyzer/ml/features.py` — jawny wybór cech, przygotowanie
  miesiąca i roku z daty oraz pipeline imputacji i kodowania kategorii.
- `src/transport_analyzer/ml/forecasting.py` — chronologiczny podział,
  Random Forest, model bazowy, ewaluacja, diagnostyka zakresów treningowych
  i zapis lokalnego artefaktu.
- `pages/4_Prognozowanie.py` — metryki modelu, wykresy i formularz prognozy.
- `src/transport_analyzer/ml/anomaly_detection.py` — odchylenia kosztów,
  poziomy ostrzeżeń, ewaluacja i filtrowanie wyników.
- `pages/5_Anomalie.py` — analiza ostrzeżeń na niezależnym teście.
- `src/transport_analyzer/services/simulation.py` — walidacja parametrów,
  prognoza nowego zlecenia, porównywalne grupy przewoźników i ocena ofert.
- `pages/6_Symulator.py` — formularz symulacji, prognoza, ranking i porównanie
  oferty w interfejsie Streamlit.
- `src/transport_analyzer/services/report_export.py` — filtrowanie danych
  raportu, arkusze analiz i bezpieczne formatowanie skoroszytu XLSX w pamięci.
- `pages/7_Raporty.py` — filtry zakresu raportu, podgląd KPI i pobieranie pliku.
- `pages/8_Ustawienia.py` — konfiguracja progów, porównywalności, tabel
  i filtrów zapisywana w bieżącej sesji.
- `src/transport_analyzer/services/settings.py` — wspólne wartości domyślne
  i walidacja ustawień sesji.
- `tests/test_cost_analysis.py` — testy filtrów, agregacji i porównania okresów.
- `tests/test_settings.py` — testy walidacji ustawień, sesji i filtrów domyślnych.
- `tests/test_report_export.py` — testy arkuszy, filtrów, metryk, formatowania
  i zabezpieczenia tekstu w Excelu.
- `tests/test_simulation.py` — testy wejścia, przewidywania, danych historycznych,
  rankingu, porównania oferty i potencjalnych oszczędności.
- `tests/test_forecasting.py` — testy przygotowania cech, chronologii,
  ewaluacji, prognoz i trwałości artefaktu.
- `tests/test_anomaly_detection.py` — testy odchyleń, progów, metryk i
  niezależności testu.
- `.artifacts/forecasting_model.joblib` — lokalny model wytrenowany przez
  aplikację (pomijany przez Git).
- `data/generated/transport_orders.csv` — lokalnie generowany zestaw danych
  (pomijany przez Git).
- `pages/` — strony aplikacji.
- `src/transport_analyzer/data/` — generator, walidacja i repozytorium danych.
- `src/transport_analyzer/analytics/` — KPI, filtry, agregacje i analiza
  przewoźników.
- `src/transport_analyzer/ml/` — przygotowanie cech i prognozowanie.
- `tests/` — testy generatora, repozytorium, dashboardu i analizy
  przewoźników.
- `.github/workflows/` — miejsce na automatyzację GitHub Actions.

Zestaw CSV powstaje automatycznie przy pierwszym uruchomieniu aplikacji.
Można go odtworzyć przyciskiem „Wygeneruj ponownie dane syntetyczne”.
Dashboard jest dostępny z menu bocznego lub linku na stronie głównej. Koszt/km
wyświetlany na pulpicie jest ważony jako suma kosztów podzielona przez sumę
kilometrów; na wykresie kierunków FTL i LTL prezentowane są osobno. Są to
analizy opisowe syntetycznych zleceń, nie prognozy ani rekomendacje AI.

Porównania przewoźników są grupowane według kierunku, rodzaju transportu,
pojazdu, przedziału odległości, wykorzystania ładowności oraz roku. Grupa
wymaga co najmniej 5 zleceń i 2 przewoźników; ranking dodatkowo wymaga
minimum 3 zleceń przewoźnika w co najmniej 2 grupach. Anomalie generatora są
domyślnie wyłączone. Szacunki oszczędności dotyczą tylko zleceń z peerami
w kwalifikującej się grupie i nie gwarantują dostępności oferty ani ceny.

## Prognozowanie kosztów

Strona „Prognozowanie kosztów z AI” wykorzystuje `RandomForestRegressor`.
Model bazowy to `DummyRegressor` przewidujący medianę. Oba modele są
porównywane na tym samym niezależnym, chronologicznym zbiorze testowym.
Raportowane MAE, RMSE, R² i MAPE są obliczane podczas ewaluacji, a nie
wpisywane jako stałe wartości.

Do modelu trafiają wyłącznie: odległość, kraj załadunku, kraj dostawy, rodzaj
transportu, typ pojazdu, masa ładunku oraz miesiąc i rok wyprowadzone z daty.
Koszt docelowy to `transport_cost_eur`. `carrier_id`, `order_id`,
`cost_per_km` i `is_anomaly` nie są cechami wejściowymi. Imputacja braków
oraz kodowanie one-hot są częścią `Pipeline` i uczą się wyłącznie na części
treningowej.

Podział około 80/20 odbywa się chronologicznie przed filtrowaniem anomalii,
bez rozdzielania rekordów z tej samej daty. Oznaczone anomalie generatora są
wykluczane tylko z treningu; test pozostaje nienaruszony i może zawierać takie
rekordy. W efekcie liczba obserwacji użytych do dopasowania modelu jest
mniejsza niż 80% całego zbioru. Metryki testowe odzwierciedlają również
wpływ syntetycznych anomalii. To demonstracyjna procedura bazowa, nie
potwierdza, że takie etykiety ani rozkład będą dostępne w rzeczywistej
logistyce.

Permutation importance jest liczona na teście i opisuje zależność jakości
modelu od cech, nie związek przyczynowy. Pokazywany zakres kosztu jest
orientacyjny: wykorzystuje 10. i 90. percentyl błędów testowych i nie jest
formalnym ani skalibrowanym przedziałem ufności.

Model i manifest sumy kontrolnej są przechowywane lokalnie w `.artifacts/`.
Przy kolejnych uruchomieniach artefakt jest ponownie wczytywany, jeśli pasuje
do bieżącego zbioru i schematu cech; zmiana zbioru powoduje ponowne trenowanie.
Aplikacja nie przyjmuje plików modeli od użytkownika. Joblib opiera się na
serializacji Python, dlatego nie należy ręcznie podmieniać ani wczytywać
niezaufanych artefaktów. Manifest wykrywa uszkodzenie pliku, ale nie jest
podpisem kryptograficznym.

Wartości widoczne na stronie prognozowania po uruchomieniu są rzeczywistymi
metrykami policzonymi dla lokalnego, syntetycznego zbioru i bieżącej wersji
Scikit-learn. Zmiana danych lub wersji biblioteki powoduje ponowne trenowanie
i może zmienić wyniki. Nie są to rynkowe stawki ani obietnica dokładności
komercyjnej. Model został wytrenowany wyłącznie na danych syntetycznych; nie
jest rzeczywistym cennikiem transportowym ani ofertą przewoźnika.

Przykładowy pomiar na zestawie generatora z seedem `42` (Scikit-learn 1.9.1):

| Model | MAE (EUR) | RMSE (EUR) | R² | MAPE |
|---|---:|---:|---:|---:|
| Random Forest | 113,08 | 230,54 | 0,9318 | 9,04% |
| DummyRegressor (mediana) | 694,24 | 935,59 | -0,1226 | 108,36% |

W tym podziale 4000 rekordów znalazło się w chronologicznej części treningowej
przed filtrowaniem, 204 oznaczone anomalie z niej wyłączono, a model dopasowano
na 3796 rekordach. Test zawierał 1000 rekordów, w tym 46 oznaczonych anomalii;
jego zakres dat to 2026-08-06–2026-12-31. Są to wyniki konkretnego uruchomienia,
a nie stałe wyniki gwarantowane po zmianie środowiska lub danych.

## Symulator kosztów i przewoźników

Strona „Symulator kosztów i przewoźników” przyjmuje kraj i miejscowość
załadunku oraz dostawy, ręcznie podaną odległość, typ transportu, pojazd,
masę i planowaną datę. Lista miejscowości i limity masy pochodzą ze schematu
danych projektu. System odrzuca m.in. niezgodną miejscowość, nieprawidłową
masę lub pojazd niepasujący do rodzaju transportu. Odległość nie jest
wyznaczana automatycznie.

Prognozę bazową wykonuje zapisany `RandomForestRegressor` niezależny od
przewoźnika. Wyświetlany koszt/km to prognoza podzielona przez odległość.
Orientacyjny zakres wykorzystuje błędy testowe istniejącego modelu i nie
jest formalnym ani skalibrowanym przedziałem ufności.

Ranking korzysta z istniejących kohort analitycznych: kierunku
kraj–kraj, rodzaju transportu, pojazdu, przedziału odległości, wykorzystania
ładowności i roku. Zlecenia generatora oznaczone jako anomalie są wyłączane
z odniesień historycznych. Do rankingu i korekt przewoźników trafiają tylko
rekordy wcześniejsze niż początek chronologicznego testu modelu; rekordy
testowe nie wpływają na te szacunki. Grupa wymaga co najmniej 5 zleceń i
2 przewoźników, a przewoźnik w rankingu musi mieć co najmniej 3 obserwacje.
Jeżeli tych warunków nie spełniono, aplikacja pokazuje ostrzeżenie zamiast
tworzyć ranking.

Orientacyjny koszt przewoźnika jest obliczany z prognozy AI i mediany jego
historycznego odchylenia od porównywalnych przewoźników:
`prognoza AI × (1 + mediana odchylenia [%] / 100)`. To szacunek na podstawie
danych historycznych, nie oferta handlowa. Porównanie ręcznie wprowadzonej
oferty wykorzystuje wspólne progi z modułu detekcji anomalii: powyżej 15%
od prognozy to ostrzeżenie umiarkowane, a powyżej 30% — wysokie. Te progi
mają charakter demonstracyjny i nie dowodzą, że cena jest zawyżona.

Potencjalna oszczędność to wyłącznie dodatnia różnica między ofertą a
dostępnym szacunkiem historycznym wybranego przewoźnika. Jeśli brak
wiarygodnego kosztu referencyjnego, aplikacja nie wylicza oszczędności.
Wynik nie gwarantuje dostępności przewoźnika, oferty ani rzeczywistej
korzyści. Wszystkie dane są syntetyczne, więc ranking i prognoza nie
odzwierciedlają rynku ani poufnych stawek firmowych.

## Szczegółowa analiza kosztów

Strona „Szczegółowa analiza kosztów” korzysta ze wspólnych filtrów, KPI i
agregacji. Obejmuje koszty w czasie, FTL/LTL, kraje, przedziały odległości,
ważony koszt/km według kierunku, rozkład kosztów zleceń i porównanie bieżącego
okresu z poprzednim równym okresem. Tabela pokazuje też opisowe odchylenie od
średniego kosztu w aktualnym filtrowanym zbiorze; nie jest to wynik AI.

Łączna wartość kierunku i jego stawka jednostkowa są rozdzielone. Kierunek
generujący największy łączny koszt nie musi mieć najwyższego ważonego
kosztu/km. Brak danych w poprzednim okresie jest sygnalizowany jako brak bazy
porównawczej, zamiast wyliczania procentowej zmiany od zera.

## Ustawienia aplikacji

Panel „Ustawienia aplikacji” zapisuje konfigurację w Streamlit Session State,
czyli w bieżącej sesji użytkownika. Domyślne progi ostrzeżeń pozostają równe
15% i 30%; początkowe progi porównywalności to 5 zleceń i 2 przewoźników
w grupie, a ranking ogólny wymaga 3 zleceń w co najmniej 2 grupach.
Można ustawić także liczbę wyświetlanych wierszy, miejsca dziesiętne i
domyślne kraje oraz rodzaj transportu. Niepoprawna konfiguracja nie jest
zapisywana.

Progi ostrzeżeń wpływają na bieżący widok anomalii, ocenę oferty w symulatorze
i etykiety w eksporcie. Referencyjne metryki detekcji na końcowym teście nadal
korzystają z domyślnego progu i nie zmieniają się wraz z ustawieniami.
Zmiana parametrów sesji nie uruchamia treningu modelu. Panel informacji o
modelu wczytuje istniejący lokalny artefakt wyłącznie do odczytu i nie trenuje
nowego.

## Zakres danych treningowych i ograniczenia rankingu

Formularz prognozy i symulator porównują odległość, masę i datę z zakresami
części treningowej, a kierunek, typ transportu i pojazd z kategoriami
rzeczywiście występującymi w treningu. Dodatkowo liczą podobne rekordy
treningowe dla tego samego kierunku, typu i pojazdu, w granicach ±20%
odległości i ±25% masy. W obliczeniach pomijane są syntetyczne anomalie
wyłączone z treningu. Osobne ostrzeżenia dotyczą wartości poza zakresem,
nieobecnych kategorii/kierunku oraz małej liczby podobnych obserwacji.
Nie są to matematyczne poziomy pewności.

Ranking ogólny używa konfigurowalnych progów liczby grup i obserwacji.
Ranking symulatora jest celowo ograniczony do jednej grupy dopasowanej do
konkretnego zlecenia; wyświetla liczebność porównywalnych zleceń, przewoźników
i spełnionych progów, a przy niewystarczającej próbie nie tworzy rankingu.
Nie należy utożsamiać tego wyniku z rankingiem ogólnym.

## Raporty i eksport Excel

Strona „Raporty i eksport Excel” pozwala łączyć filtry zakresu dat, kraju
załadunku i dostawy, przewoźnika, rodzaju transportu oraz pojazdu. Podgląd KPI
aktualizuje się po każdej zmianie, a plik XLSX powstaje w pamięci dopiero po
wybraniu polecenia generowania raportu. Zawartość pliku odpowiada bieżącym
filtrom; przy braku wyników eksport nadal zawiera arkusze z nagłówkami i
podsumowaniem zerowym.

Raport może zawierać arkusze: Podsumowanie, Transporty, Przewoźnicy, Anomalie,
Prognozowanie AI, Potencjalne oszczędności i Metodologia. Domyślnie zaznaczone
są wszystkie. Porównanie przewoźników i oszczędności korzystają z istniejącego
`carrier_analysis`; uwzględniają wyłącznie porównywalne grupy, a oznaczone
anomalia generatora są z nich wykluczone. Arkusz Prognozowanie AI przedstawia
metryki istniejącej ewaluacji na całym niezależnym chronologicznym zbiorze
testowym, niezależnie od filtrów raportu.

Arkusz Anomalie oddziela oznaczenie generatora od ostrzeżenia AI. Rekordy
końcowego testu używają jego zapisanych prognoz; rekordy spoza testu są
oznaczone jako diagnostyczne, a nie niezależna ocena skuteczności. Plik
zawiera formaty walut EUR, udziałów procentowych i dat, filtry tabel,
zamrożone nagłówki, szerokości kolumn z limitem i wyróżnione ostrzeżenia.
Tekst zaczynający się od znaków interpretowanych przez Excel jako formuły
jest zapisywany jako bezpieczny tekst.

Potencjalne oszczędności nie obejmują zleceń z nieporównywalnych grup i nie
gwarantują dostępności tańszego przewoźnika ani rzeczywistej korzyści. Model,
ostrzeżenia i wszystkie zestawienia bazują na danych syntetycznych; raport
nie jest cennikiem, ofertą handlową ani poradą zakupową.

## Wykrywanie potencjalnie zawyżonych stawek

Strona „Wykrywanie potencjalnych anomalii” wykorzystuje zapisany
`RandomForestRegressor` do oszacowania kosztu, a następnie liczy:

- różnica w EUR = koszt rzeczywisty − prognoza AI;
- odchylenie (%) = różnica / prognoza AI × 100.

Nie tworzono drugiego regresora. Analizowane są rekordy z końcowego,
chronologicznego zbioru testowego prognozowania; dane, daty i wartości
rzeczywiste są sprawdzane względem zapisanej ewaluacji modelu. Żaden rekord
użyty do trenowania regresora nie trafia do oceny detekcji. `is_anomaly` nie
jest cechą predykcyjną ani elementem wyliczania ostrzeżenia — służy wyłącznie
do porównania ostrzeżeń z kontrolowanymi etykietami na teście.

Domyślne progi demonstracyjne są następujące: do 15% włącznie — brak
ostrzeżenia, powyżej 15% do 30% włącznie — ostrzeżenie umiarkowane, powyżej
30% — wysokie. Próg powyżej 15% wyznacza dodatnią klasę dla referencyjnej
ewaluacji. Progi można zmieniać w panelu strony; wpływa to na ostrzeżenia,
tabelę i wykresy scenariusza. Referencyjne metryki i macierz pomyłek pozostają
niezmienne: są liczone dla całego testu i domyślnego progu 15%, a nie dla
bieżących filtrów ani eksperymentalnych progów. Progi nie zostały
skalibrowane ani dobrane na podstawie końcowego testu. Jeśli będą kalibrowane
w przyszłości, należy użyć wcześniejszego, chronologicznego zbioru
walidacyjnego i pozostawić końcowy test nietknięty.

### Wyniki detekcji

Na tym samym końcowym teście, przy progu ostrzeżenia >15%:

| Metryka | Wynik |
|---|---:|
| Precision | 0,3409 |
| Recall | 0,9783 |
| F1-score | 0,5056 |
| Etykiety anomalii generatora | 46 |
| Ostrzeżenia AI | 132 |
| True Positives | 45 |
| False Positives | 87 |
| False Negatives | 1 |
| True Negatives | 867 |

Macierz pomyłek ma układ wiersze = etykieta generatora (normalne, anomalia),
kolumny = decyzja AI (brak ostrzeżenia, ostrzeżenie):

```text
[[867, 87],
 [  1, 45]]
```

Wyniki pokazują, że ostrzeżenia AI i anomalie generatora to odrębne grupy.
Dodatnie odchylenie to sygnał do sprawdzenia, a nie dowód zawyżenia ceny:
model nie uwzględnia wszystkich warunków handlowych, dostępności przewoźnika
ani przyczyn różnic stawek. Suma dodatnich różnic nie jest gwarantowaną
oszczędnością. Wartości skuteczności dotyczą wyłącznie syntetycznego zbioru
testowego i nie potwierdzają skuteczności na rzeczywistych danych
transportowych.

## Licencja

Licencja projektu nie została jeszcze wybrana.
