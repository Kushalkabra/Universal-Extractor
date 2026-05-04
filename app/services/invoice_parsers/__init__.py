from typing import Any, Callable, Dict

from app.services.invoice_parsers.amazon import apply_amazon_parser
from app.services.invoice_parsers.flipkart import apply_flipkart_parser
from app.services.invoice_parsers.swiggy import apply_swiggy_parser
from app.services.invoice_parsers.zomato import apply_zomato_parser

ParserFn = Callable[[Dict[str, Any], str, Dict[str, Callable[..., Any]]], None]

PARSER_REGISTRY: dict[str, ParserFn] = {
    "invoice_amazon": apply_amazon_parser,
    "invoice_swiggy": apply_swiggy_parser,
    "invoice_zomato": apply_zomato_parser,
    "invoice_flipkart": apply_flipkart_parser,
}


def apply_subtype_parser(
    payload: Dict[str, Any],
    text: str,
    subtype: str,
    helpers: Dict[str, Callable[..., Any]],
) -> None:
    parser = PARSER_REGISTRY.get(subtype)
    if parser:
        parser(payload, text, helpers)

