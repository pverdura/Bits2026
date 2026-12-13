# Bits2026

Aplicació web per a la predicció de necessitats en pacients amb ELA (sonda d'alimentació i VNI).
És un servidor Node amb Express: serveix les vistes EJS de `src/views` i els fitxers estàtics de `src/public`.

> **Per executar-ho cal demanar-nos les dades.** El repositori no inclou dades de pacients (PRO-ACT, acord d'ús de
> dades): sense `src/public/data/patients.json` el dashboard no mostra cap pacient, i per tornar a entrenar els models
> de `model/` calen els fitxers de PRO-ACT. Escriviu-nos i us els facilitem (vegeu «Dades dels pacients» i
> `model/README.md`).

## Requisits

- Node.js 18 o superior (provat amb Node 26)
- npm

## Executar en local

```bash
npm install
# abans d'arrencar, copia les dades que us haurem passat a src/public/data/patients.json
npm start
```

El servidor escolta al port 8080. Obre:

| Pàgina | Adreça |
|---|---|
| Menú (doctor / pacient) | http://localhost:8080/ |
| Dashboard del doctor | http://localhost:8080/doctor.html |

Si el port 8080 ja està ocupat, tria'n un altre amb la variable `PORT`:

```bash
PORT=3000 npm start
```

## Deploy

No hi ha cap pas de compilació: n'hi ha prou amb copiar el repositori, instal·lar les dependències i arrencar el servidor.

### En un servidor propi

```bash
git clone https://github.com/pverdura/Bits2026.git
cd Bits2026
npm install --omit=dev
# copia aquí src/public/data/patients.json (vegeu «Dades dels pacients»)
PORT=8080 npm start
```

Perquè el servidor segueixi en marxa en tancar la sessió i es reiniciï si cau, fes servir un gestor de processos, per exemple [pm2](https://pm2.keymetrics.io/):

```bash
npm install -g pm2
PORT=8080 pm2 start src/server.js --name bits2026
pm2 save
```

Per actualitzar a una versió nova:

```bash
git pull
npm install --omit=dev
pm2 restart bits2026
```

### En una plataforma d'allotjament (Render, Railway, Fly.io…)

Connecta-hi el repositori i configura:

| Camp | Valor |
|---|---|
| Ordre d'instal·lació | `npm install` |
| Ordre d'arrencada | `npm start` |
| Port | el que doni la plataforma a la variable `PORT` (el servidor ja la llegeix) |

Com que `patients.json` no és al repositori, en aquestes plataformes el dashboard no tindrà dades si no les hi fas arribar per una altra via (per exemple un disc persistent o un fitxer secret de la plataforma).

## Dades dels pacients

El dashboard del doctor llegeix `src/public/data/patients.json`. **Aquest fitxer no és al repositori** (és al `.gitignore`) perquè conté pacients reals de PRO-ACT. Després de clonar, demana'l a l'equip i copia'l a mà:

```bash
mkdir -p src/public/data
cp /ruta/al/patients.json src/public/data/patients.json
```

Sense aquest fitxer la pàgina mostra un avís que no ha pogut llegir les dades. Per canviar els pacients, substitueix el fitxer per un altre amb la mateixa estructura i recarrega la pàgina; no cal reiniciar el servidor.

> **Atenció:** un cop copiat al servidor, qualsevol persona que arribi a la web el pot descarregar. No facis el deploy en una adreça pública sense protegir-la amb contrasenya o restringir-ne l'accés.

## Limitacions actuals

- **Model:** s'ha entrenat i validat només amb pacients d'assajos clínics (PRO-ACT), sense validació externa; prediu quan s'arriba a la necessitat (pes −10%, FVC < 50%) i no la data del procediment ni el mes exacte, i infravalora el risc 2–5 punts en pacients bulbars, grans i ràpids, de manera que cal recalibrar-lo amb pacients de cada hospital abans de fer-lo servir.
- El botó «Nova visita +» afegeix la visita només a la memòria del navegador: es perd en recarregar i no calcula cap predicció nova.
- La tipografia (Libre Franklin) es carrega de Google Fonts; sense connexió es fa servir la lletra del sistema.
- No hi ha autenticació d'usuaris.
