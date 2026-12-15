const {
    app,
} = require('./app');

const PORT = process.env.PORT || 8080;

app.listen(PORT, () => {
    console.log(`Servidor escoltant en el port ${PORT}`);
});

// Menu on els usuaris poden seleccionar si fer login de doctor o veure la informació de la app
app.get('/', (req, res) => {
    res.render('menu');
    return res;
});

// Menu del doctor
app.get('/dashboard', (req, res) => {
    res.render('dashboard');
    return res;
});

// El model a alt nivell, per als metges: què prediu, com llegir-lo i la millora respecte d'una regla senzilla
app.get('/model', (req, res) => {
    res.render('model');
    return res;
});
