import pytest

from taxrag.normalize import normalize


@pytest.mark.parametrize(
    "cyrillic, latin",
    [
        ("Порез на доходак грађана", "Porez na dohodak građana"),
        ("Члан 40", "Član 40"),
        ("Љубав, Његош, џеп", "Ljubav, Njegoš, džep"),
        ("ЗЕМЉИШТЕ, ЊЕГОШ, УПРАВЉАЊ", "ZEMLJIŠTE, NJEGOŠ, UPRAVLJANJ"),
        ("већи од 6.000.000 динара, 20%", "veći od 6.000.000 dinara, 20%"),
        ("„Службени  гласник”\u00a0РС \nЧлан 1.", '"Službeni glasnik" RS\nČlan 1.'),
        ("Već latinica: šđčćž", "Već latinica: šđčćž"),
    ],
)
def test_normalize(cyrillic, latin):
    assert normalize(cyrillic) == latin
