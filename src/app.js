// We set up the modules
const express = require('express');
const app = express();

app.set('view engine', 'ejs');
app.set('views', __dirname + '/views');

app.use(express.urlencoded({ extended: true }));
app.use(express.json());
app.use(express.static(__dirname + '/public'));
app.use('/assets', express.static(__dirname + '/public/css'));


module.exports = {
    app: app,
};
