const {
    app,
} = require('./app');

const PORT = process.env.PORT || 8080;
var _id = 0;

app.listen(PORT, () => {
    console.log(`Servidor escoltant en el port ${PORT}`);
});

// Menu on els usuaris poden seleccionar si fer login de doctor o pacient
app.get('/', (req, res) => {
    res.render('menu');
    return res;
});

// Menu del doctor
app.get('/doctor', (req, res) => {
    res.redirect('/doctor/pacients');
    return res;
});

// Llistat de pacients
app.get('/doctor/pacients', (req, res) => {
    res.render('llistat');
    return res;
});

// Menu del pacient
app.get('/pacient', (req, res) => {
    res.redirect('/pacient/form/' + _id);
    return res;
});

// Dashboard amb la informació del pacient
app.get(/\/pacient\/info\/(.*)/, (req, res) => {
    const id = req.params[0];

    res.render('informacio', {id});
    return res;
});

// Dashboard amb el formulari del pacient
app.get(/\/pacient\/form\/(.*)/, (req, res) => {
    const id = req.params[0];

    res.render('formulari', {id});
    return res;
});

